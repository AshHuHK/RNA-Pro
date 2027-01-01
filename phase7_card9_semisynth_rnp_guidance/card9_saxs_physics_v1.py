"""Phase 7 Card #9 (Stage A1) — X-ray SAXS Truth Simulator & Inference Scorer.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation enforcing an
explicit anti-inverse-crime separation between:
  1. Truth Forward Simulator (`oracle_gen`):
     - All-atom Cromer-Mann 4-Gaussian + c X-ray form factors (C, N, O, P, S, H)
     - Explicit displaced-solvent excluded-volume Gaussian correction
     - Explicit SE(3)-equivariant & atom-permutation-invariant hydration shell
     - Chunked/blocked pairwise Debye accumulator (O(block_size^2) memory)
     - Continuous disjoint [q_work | gap | q_hold] grid + correlated/shot noise
  2. Inference Scorer (`blind_solver`):
     - Reduced coarse-grained model (1-bead protein CA + 3-bead RNA P/C4'/base)
     - Strictly `q_work`-only Rg estimation, whitening, and nuisance projection
     - Projected singular-value identifiability in localization-weak subspace +
       proper-SE(3) Kabsch RMSD distant-alias guard + fail-closed status gating.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist

# ---------------------------------------------------------------------------
# International Tables for Crystallography Vol. C (Table 6.1.1.4)
# Neutral-atom Cromer-Mann 4-Gaussian + c X-ray form-factor coefficients.
# f_vac(s) = sum_{k=1}^4 a_k * exp(-b_k * s^2) + c, where s = q / (4 * pi) [A^-1].
# ---------------------------------------------------------------------------
CROMER_MANN_COEFFS: Dict[str, Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float], float]] = {
    "H": (
        (0.489918, 0.262003, 0.196767, 0.049879),
        (20.65930, 7.740390, 49.55190, 2.201590),
        0.001305,
    ),
    "C": (
        (2.310000, 1.020000, 1.588600, 0.865000),
        (20.84390, 10.20750, 0.568700, 51.65120),
        0.215600,
    ),
    "N": (
        (12.21260, 3.132200, 2.012500, 1.166300),
        (0.005700, 9.893300, 28.99750, 0.582600),
        -11.52900,
    ),
    "O": (
        (3.048500, 2.286800, 1.546300, 0.867000),
        (13.27710, 5.701100, 0.323900, 32.90890),
        0.250800,
    ),
    "P": (
        (6.434500, 4.179100, 1.780000, 1.490800),
        (1.906700, 27.15700, 0.526000, 68.16450),
        1.114900,
    ),
    "S": (
        (6.905300, 5.203400, 1.437900, 1.586300),
        (1.467900, 22.21510, 0.253600, 56.17200),
        0.866900,
    ),
}

# Displaced solvent excluded atomic volumes v_i [A^3] and Gaussian radii r_i [A]
# for f_eff(q) = f_vac(q) - rho_solv * v_i * exp(-q^2 * r_i^2 / 4).
BULK_WATER_RHO_E_PER_A3: float = 0.334
HYDRATION_EXCESS_RHO_E_PER_A3: float = 0.0334  # ~10% excess electron density
HYDRATION_WATER_VOL_A3: float = 30.0
HYDRATION_WATER_RADIUS_A: float = 1.93

ATOMIC_EXCLUDED_VOL_A3: Dict[str, float] = {
    "H": 5.15,
    "C": 16.44,
    "N": 12.14,
    "O": 11.49,
    "P": 21.60,
    "S": 19.86,
}

ATOMIC_SOLVENT_RADIUS_A: Dict[str, float] = {
    elem: float((3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0))
    for elem, vol in ATOMIC_EXCLUDED_VOL_A3.items()
}

# Intentionally mismatched inference-side coarse bead parameters (anti-inverse-crime):
# Preserves physical X-ray RNP protein-vs-RNA excess contrast (~1 : 1.85) while
# omitting Cromer-Mann atomic form factors, per-atom solvent displacement, and hydration shell.
COARSE_BEAD_PARAMS: Dict[str, Tuple[float, float]] = {
    "PROT_CA": (10.0, 2.00),     # (effective contrast electrons, effective Gaussian radius A)
    "RNA_P": (8.5, 1.75),
    "RNA_SUGAR": (4.5, 1.90),
    "RNA_BASE": (5.5, 2.10),
}

RNA_PHOSPHATE_NAMES = frozenset({"P", "OP1", "OP2", "O1P", "O2P", "O5'", "O3'"})
RNA_SUGAR_NAMES = frozenset({"C5'", "C4'", "O4'", "C3'", "C2'", "O2'", "C1'"})


# ---------------------------------------------------------------------------
# Validation Helpers (0 ast.Assert)
# ---------------------------------------------------------------------------
def _require_1d_float_array(arr: Any, name: str, allow_zero: bool = False, strictly_increasing: bool = False) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D float array.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    if allow_zero:
        if np.any(out < 0.0):
            raise ValueError(f"{name} must be non-negative.")
    else:
        if np.any(out <= 0.0):
            raise ValueError(f"{name} must be strictly positive.")
    if strictly_increasing and out.size > 1:
        if np.any(np.diff(out) <= 0.0):
            raise ValueError(f"{name} must be strictly increasing.")
    return out


def _require_coords(coords: Any, name: str = "coords") -> np.ndarray:
    out = np.asarray(coords, dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != 3 or out.shape[0] == 0:
        raise ValueError(f"{name} must have shape (N, 3) with N >= 1.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    return out


# ---------------------------------------------------------------------------
# Form Factors & Hydration Shell Construction (Truth-Side)
# ---------------------------------------------------------------------------
def cromer_mann_vacuum_form_factor(element: str, q_grid: np.ndarray) -> np.ndarray:
    """Evaluate exact Cromer-Mann atomic X-ray vacuum form factor f_vac(q)."""
    elem = str(element).strip().upper()
    if elem not in CROMER_MANN_COEFFS:
        raise ValueError(f"Unsupported element symbol for Cromer-Mann table: {element!r}")
    q = _require_1d_float_array(q_grid, "q_grid", allow_zero=True)
    a_vals, b_vals, c_val = CROMER_MANN_COEFFS[elem]
    s_sq = (q / (4.0 * math.pi)) ** 2
    f_vac = np.full_like(q, float(c_val), dtype=np.float64)
    for a_k, b_k in zip(a_vals, b_vals):
        f_vac += float(a_k) * np.exp(-float(b_k) * s_sq)
    return f_vac


def atomic_effective_form_factor(
    element: str,
    q_grid: np.ndarray,
    include_solvent: bool = True,
    rho_solv: float = BULK_WATER_RHO_E_PER_A3,
) -> np.ndarray:
    """Evaluate f_eff(q) = f_vac(q) - rho_solv * v_i * exp(-q^2 * r_i^2 / 4)."""
    elem = str(element).strip().upper()
    q = _require_1d_float_array(q_grid, "q_grid", allow_zero=True)
    f_vac = cromer_mann_vacuum_form_factor(elem, q)
    if not include_solvent:
        return f_vac
    if rho_solv < 0.0 or not math.isfinite(rho_solv):
        raise ValueError("rho_solv must be finite and non-negative.")
    v_i = ATOMIC_EXCLUDED_VOL_A3[elem]
    r_i = ATOMIC_SOLVENT_RADIUS_A[elem]
    displaced = float(rho_solv) * float(v_i) * np.exp(-0.25 * (q ** 2) * (r_i ** 2))
    return f_vac - displaced


def build_se3_invariant_hydration_shell(
    coords: np.ndarray,
    nbr_cutoff_a: float = 6.5,
    burial_threshold: float = 8.0,
    shell_offset_a: float = 2.8,
    min_normal_norm: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate SE(3)-equivariant & atom-permutation-invariant hydration dummy atoms.

    For each atom i, computes a smooth neighbor-weighted inward vector u_i and
    coordination number c_i over neighbors within `nbr_cutoff_a`. Solvent-exposed
    atoms (c_i < burial_threshold and ||u_i|| > min_normal_norm) receive a dummy
    water scatterer along the outward unit normal -u_i / ||u_i|| at offset
    `shell_offset_a` with exposure weight s_i = 1 - c_i / burial_threshold.

    Both pairwise distances and exposure weights are strictly invariant under
    arbitrary SE(3) rigid transformations and arbitrary atom permutations.
    """
    pts = _require_coords(coords, "coords")
    n_atoms = pts.shape[0]
    if n_atoms < 2:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if nbr_cutoff_a <= 0.0 or burial_threshold <= 0.0 or shell_offset_a <= 0.0:
        raise ValueError("Hydration shell geometric parameters must be strictly positive.")

    # Compute neighbor coordination & inward vectors in bounded chunks
    chunk = 256
    inward = np.zeros((n_atoms, 3), dtype=np.float64)
    coord_num = np.zeros((n_atoms,), dtype=np.float64)

    for i0 in range(0, n_atoms, chunk):
        i1 = min(i0 + chunk, n_atoms)
        p_i = pts[i0:i1]  # (bi, 3)
        for j0 in range(0, n_atoms, chunk):
            j1 = min(j0 + chunk, n_atoms)
            p_j = pts[j0:j1]  # (bj, 3)
            diff = p_j[None, :, :] - p_i[:, None, :]  # (bi, bj, 3)
            dist = np.linalg.norm(diff, axis=2)  # (bi, bj)
            mask = (dist > 1e-12) & (dist < nbr_cutoff_a)
            if not np.any(mask):
                continue
            w = np.zeros_like(dist)
            w[mask] = (1.0 - dist[mask] / nbr_cutoff_a) ** 2
            coord_num[i0:i1] += np.sum(w, axis=1)
            safe_dist = np.where(mask, dist, 1.0)
            unit_vec = diff / safe_dist[:, :, None]
            inward[i0:i1] += np.sum(w[:, :, None] * unit_vec, axis=1)

    norms = np.linalg.norm(inward, axis=1)
    exposed_mask = (coord_num < burial_threshold) & (norms > min_normal_norm)
    if not np.any(exposed_mask):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    outward_unit = -inward[exposed_mask] / norms[exposed_mask, None]
    hyd_coords = pts[exposed_mask] + shell_offset_a * outward_unit
    hyd_weights = np.clip(1.0 - coord_num[exposed_mask] / burial_threshold, 0.0, 1.0)
    return hyd_coords, hyd_weights


def _assemble_truth_scatterers(
    coords: np.ndarray,
    elements: Sequence[str],
    q_grid: np.ndarray,
    include_solvent: bool = True,
    include_hydration: bool = True,
    rho_solv: float = BULK_WATER_RHO_E_PER_A3,
    hyd_excess_rho: float = HYDRATION_EXCESS_RHO_E_PER_A3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build combined (scatterer_coords, form_factor_matrix[n_q, N_tot])."""
    pts = _require_coords(coords, "coords")
    q = _require_1d_float_array(q_grid, "q_grid", allow_zero=True)
    if len(elements) != pts.shape[0]:
        raise ValueError("elements length must match coords.shape[0].")

    unique_elems = sorted({str(e).strip().upper() for e in elements})
    ff_cache: Dict[str, np.ndarray] = {
        elem: atomic_effective_form_factor(
            elem, q, include_solvent=include_solvent, rho_solv=rho_solv
        )
        for elem in unique_elems
    }
    n_q = q.size
    n_atoms = pts.shape[0]
    atom_ff = np.empty((n_q, n_atoms), dtype=np.float64)
    for idx, elem in enumerate(elements):
        atom_ff[:, idx] = ff_cache[str(elem).strip().upper()]

    if not include_hydration:
        return pts, atom_ff

    hyd_coords, hyd_weights = build_se3_invariant_hydration_shell(pts)
    if hyd_coords.shape[0] == 0:
        return pts, atom_ff

    base_hyd_ff = (
        float(hyd_excess_rho)
        * HYDRATION_WATER_VOL_A3
        * np.exp(-0.25 * (q ** 2) * (HYDRATION_WATER_RADIUS_A ** 2))
    )
    hyd_ff = base_hyd_ff[:, None] * hyd_weights[None, :]
    all_coords = np.vstack([pts, hyd_coords])
    all_ff = np.hstack([atom_ff, hyd_ff])
    return all_coords, all_ff


# ---------------------------------------------------------------------------
# Chunked Pairwise Debye Accumulator + Small-N Dense Reference Verifier
# ---------------------------------------------------------------------------
def compute_debye_chunked_from_scatterers(
    coords: np.ndarray,
    form_factors: np.ndarray,
    q_grid: np.ndarray,
    block_size: int = 128,
) -> np.ndarray:
    """Chunked/blocked exact pairwise Debye accumulator (O(block_size^2) memory).

    NEVER allocates a dense (n_q, N, N) or (N, N) pairwise tensor.
    """
    pts = _require_coords(coords, "coords")
    q = _require_1d_float_array(q_grid, "q_grid", allow_zero=True)
    ff = np.asarray(form_factors, dtype=np.float64)
    if ff.ndim != 2 or ff.shape != (q.size, pts.shape[0]):
        raise ValueError("form_factors must have shape (len(q_grid), N_scatterers).")
    if not np.all(np.isfinite(ff)):
        raise ValueError("form_factors contains non-finite values.")
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer.")

    n_q = q.size
    n_tot = pts.shape[0]
    q_over_pi = q / math.pi
    intensity = np.zeros((n_q,), dtype=np.float64)

    for i0 in range(0, n_tot, block_size):
        i1 = min(i0 + block_size, n_tot)
        p_i = pts[i0:i1]
        ff_i = ff[:, i0:i1]

        # Diagonal block: includes exact self-terms + 2 * upper-triangle cross-terms
        d_ii = cdist(p_i, p_i, metric="euclidean")
        np.fill_diagonal(d_ii, 0.0)
        for q_idx in range(n_q):
            s_mat = np.sinc(q_over_pi[q_idx] * d_ii)
            f_vec = ff_i[q_idx]
            intensity[q_idx] += float(f_vec @ (s_mat @ f_vec))

        # Strictly upper-triangular off-diagonal blocks (multiplied by 2)
        for j0 in range(i1, n_tot, block_size):
            j1 = min(j0 + block_size, n_tot)
            p_j = pts[j0:j1]
            ff_j = ff[:, j0:j1]
            d_ij = cdist(p_i, p_j, metric="euclidean")
            for q_idx in range(n_q):
                s_mat = np.sinc(q_over_pi[q_idx] * d_ij)
                intensity[q_idx] += 2.0 * float(ff_i[q_idx] @ (s_mat @ ff_j[q_idx]))

    return intensity


def compute_truth_allatom_saxs_chunked(
    coords: np.ndarray,
    elements: Sequence[str],
    q_grid: np.ndarray,
    include_solvent: bool = True,
    include_hydration: bool = True,
    block_size: int = 128,
    rho_solv: float = BULK_WATER_RHO_E_PER_A3,
    hyd_excess_rho: float = HYDRATION_EXCESS_RHO_E_PER_A3,
) -> np.ndarray:
    """Truth-side all-atom X-ray SAXS simulator with chunked Debye accumulator."""
    all_coords, all_ff = _assemble_truth_scatterers(
        coords=coords,
        elements=elements,
        q_grid=q_grid,
        include_solvent=include_solvent,
        include_hydration=include_hydration,
        rho_solv=rho_solv,
        hyd_excess_rho=hyd_excess_rho,
    )
    return compute_debye_chunked_from_scatterers(
        coords=all_coords,
        form_factors=all_ff,
        q_grid=q_grid,
        block_size=block_size,
    )


def compute_truth_allatom_saxs_dense_ref(
    coords: np.ndarray,
    elements: Sequence[str],
    q_grid: np.ndarray,
    include_solvent: bool = True,
    include_hydration: bool = True,
    max_scatterers: int = 1500,
    rho_solv: float = BULK_WATER_RHO_E_PER_A3,
    hyd_excess_rho: float = HYDRATION_EXCESS_RHO_E_PER_A3,
) -> np.ndarray:
    """Small-N dense reference Debye verifier for Gate 0 tolerance checks."""
    all_coords, all_ff = _assemble_truth_scatterers(
        coords=coords,
        elements=elements,
        q_grid=q_grid,
        include_solvent=include_solvent,
        include_hydration=include_hydration,
        rho_solv=rho_solv,
        hyd_excess_rho=hyd_excess_rho,
    )
    n_tot = all_coords.shape[0]
    if n_tot > max_scatterers:
        raise ValueError(
            f"Dense reference verifier refuses N={n_tot} > max_scatterers={max_scatterers}."
        )
    q = _require_1d_float_array(q_grid, "q_grid", allow_zero=True)
    d_mat = cdist(all_coords, all_coords, metric="euclidean")
    np.fill_diagonal(d_mat, 0.0)
    out = np.zeros((q.size,), dtype=np.float64)
    for q_idx, q_val in enumerate(q):
        s_mat = np.sinc((float(q_val) / math.pi) * d_mat)
        f_vec = all_ff[q_idx]
        out[q_idx] = float(np.sum(np.outer(f_vec, f_vec) * s_mat))
    return out


# ---------------------------------------------------------------------------
# Continuous Disjoint [q_work | gap | q_hold] Split & Noise Generator
# ---------------------------------------------------------------------------
def build_q_split(
    q_min: float = 0.015,
    q_work_max: float = 0.220,
    q_gap_max: float = 0.260,
    q_hold_max: float = 0.450,
    dq: float = 0.005,
) -> Dict[str, Any]:
    """Construct continuous disjoint [q_work | gap | q_hold] grids in A^-1."""
    if not (0.0 < q_min < q_work_max < q_gap_max < q_hold_max):
        raise ValueError("Require 0 < q_min < q_work_max < q_gap_max < q_hold_max.")
    if dq <= 0.0 or (q_work_max - q_min) < 5.0 * dq or (q_hold_max - q_gap_max) < 3.0 * dq:
        raise ValueError("Invalid dq or insufficient working/holdover grid points.")

    n_steps = int(round((q_hold_max - q_min) / dq)) + 1
    q_full = np.round(q_min + dq * np.arange(n_steps, dtype=np.float64), 8)
    work_mask = q_full <= (q_work_max + 1e-12)
    hold_mask = q_full >= (q_gap_max - 1e-12)
    gap_mask = (~work_mask) & (~hold_mask)

    if int(np.sum(work_mask)) < 8 or int(np.sum(hold_mask)) < 5 or int(np.sum(gap_mask)) < 1:
        raise ValueError("q split must produce non-empty q_work (>=8), gap (>=1), and q_hold (>=5).")
    if float(np.max(q_full[work_mask])) >= float(np.min(q_full[hold_mask])):
        raise ValueError("q_work and q_hold must be strictly disjoint.")

    return {
        "q_full": q_full,
        "work_mask": work_mask,
        "gap_mask": gap_mask,
        "hold_mask": hold_mask,
        "q_work": q_full[work_mask].copy(),
        "q_gap": q_full[gap_mask].copy(),
        "q_hold": q_full[hold_mask].copy(),
        "gap_width": float(np.min(q_full[hold_mask]) - np.max(q_full[work_mask])),
    }


def simulate_saxs_observation(
    I_true_full: np.ndarray,
    q_split: Dict[str, Any],
    rng: np.random.Generator,
    scale_true: Optional[float] = None,
    bg_true: Optional[float] = None,
    rel_noise_base: float = 0.015,
    high_q_noise_slope: float = 0.08,
    corr_fraction: float = 0.35,
    corr_len_q: float = 0.012,
    pure_background: bool = False,
) -> Dict[str, Any]:
    """Generate noisy SAXS observations with unknown scale, background & correlated+shot noise.

    Noise covariance is strictly block-separated across q_work and q_hold when
    corr_len_q << gap_width, and here we sample q_work and q_hold with independent
    correlated blocks respecting the gap quarantine.
    """
    q_full = _require_1d_float_array(q_split["q_full"], "q_full", allow_zero=False, strictly_increasing=True)
    I_true = np.asarray(I_true_full, dtype=np.float64)
    if I_true.shape != q_full.shape or not np.all(np.isfinite(I_true)):
        raise ValueError("I_true_full must match q_full shape and be finite.")
    if not (0.0 <= corr_fraction < 0.99):
        raise ValueError("corr_fraction must be in [0, 0.99).")
    if corr_len_q <= 0.0 or corr_len_q >= float(q_split["gap_width"]):
        raise ValueError("corr_len_q must be strictly positive and smaller than gap_width.")

    c_val = float(scale_true) if scale_true is not None else float(np.exp(rng.uniform(math.log(0.4), math.log(2.5))))
    if c_val <= 0.0 or not math.isfinite(c_val):
        raise ValueError("scale_true must be finite and strictly positive.")

    work_mask = np.asarray(q_split["work_mask"], dtype=bool)
    hold_mask = np.asarray(q_split["hold_mask"], dtype=bool)

    ref_level = float(np.max(I_true[work_mask])) if np.max(I_true[work_mask]) > 0.0 else 1.0
    b_val = float(bg_true) if bg_true is not None else float(rng.uniform(0.01, 0.06) * c_val * ref_level)

    if pure_background:
        signal_full = np.full_like(q_full, b_val if bg_true is not None else max(b_val, 1.0))
        base_scale = max(abs(float(signal_full[0])), 1.0)
        sigma_full = (rel_noise_base + high_q_noise_slope * q_full) * base_scale
    else:
        signal_full = c_val * I_true + b_val
        # Heteroscedastic shot + detector floor noise
        floor_noise = rel_noise_base * 0.15 * c_val * ref_level
        sigma_full = np.sqrt(
            (rel_noise_base * np.maximum(signal_full, 1e-12)) ** 2
            + (high_q_noise_slope * q_full * c_val * ref_level) ** 2
            + floor_noise ** 2
        )

    def _sample_block(q_blk: np.ndarray, sig_blk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dq_mat = q_blk[:, None] - q_blk[None, :]
        kernel = np.exp(-0.5 * (dq_mat / corr_len_q) ** 2)
        corr = (1.0 - corr_fraction) * np.eye(q_blk.size) + corr_fraction * kernel
        cov = np.outer(sig_blk, sig_blk) * corr
        chol = np.linalg.cholesky(cov)
        eps = chol @ rng.standard_normal(q_blk.size)
        return eps, cov

    eps_work, cov_work = _sample_block(q_full[work_mask], sigma_full[work_mask])
    eps_hold, cov_hold = _sample_block(q_full[hold_mask], sigma_full[hold_mask])

    I_work_obs = signal_full[work_mask] + eps_work
    I_hold_obs = signal_full[hold_mask] + eps_hold

    return {
        "I_work_obs": I_work_obs,
        "sigma_work": sigma_full[work_mask].copy(),
        "cov_work": cov_work,
        "I_hold_obs": I_hold_obs,
        "sigma_hold": sigma_full[hold_mask].copy(),
        "cov_hold": cov_hold,
        "I_hold_true": signal_full[hold_mask].copy(),
        "hidden_params": {
            "scale_true": c_val,
            "bg_true": b_val,
            "rel_noise_base": float(rel_noise_base),
            "high_q_noise_slope": float(high_q_noise_slope),
            "corr_fraction": float(corr_fraction),
            "corr_len_q": float(corr_len_q),
            "pure_background": bool(pure_background),
        },
    }


# ---------------------------------------------------------------------------
# Inference-Side Reduced/Coarse Representation & Debye Scorer
# ---------------------------------------------------------------------------
def coarsen_rnp_atoms(atoms: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, List[str]]:
    """Aggregate all-atom RNP candidate into coarse beads (1-bead prot CA, 3-bead RNA).

    Intentionally structurally mismatched from the truth all-atom + hydration model.
    Each atom dict requires keys: chain_id, chain_type ('protein'|'rna'), res_id,
    atom_name, coord ([x, y, z]).
    """
    if len(atoms) == 0:
        raise ValueError("atoms sequence must be non-empty.")

    grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    for atom in atoms:
        ctype = str(atom["chain_type"]).strip().lower()
        if ctype not in ("protein", "rna"):
            raise ValueError(f"Unsupported chain_type: {ctype!r}")
        key = (str(atom["chain_id"]), ctype, int(atom["res_id"]))
        grouped.setdefault(key, []).append(atom)

    bead_coords: List[np.ndarray] = []
    bead_types: List[str] = []

    for key in sorted(grouped.keys()):
        _, ctype, _ = key
        res_atoms = grouped[key]
        if ctype == "protein":
            ca_pts = [np.asarray(a["coord"], dtype=np.float64) for a in res_atoms if str(a["atom_name"]).upper() == "CA"]
            if ca_pts:
                pt = np.mean(ca_pts, axis=0)
            else:
                pt = np.mean([np.asarray(a["coord"], dtype=np.float64) for a in res_atoms], axis=0)
            bead_coords.append(pt)
            bead_types.append("PROT_CA")
        else:
            p_pts = []
            sug_pts = []
            base_pts = []
            for a in res_atoms:
                aname = str(a["atom_name"]).upper()
                coord = np.asarray(a["coord"], dtype=np.float64)
                if aname in RNA_PHOSPHATE_NAMES:
                    p_pts.append(coord)
                elif aname in RNA_SUGAR_NAMES:
                    sug_pts.append(coord)
                else:
                    base_pts.append(coord)
            all_res_pts = [np.asarray(a["coord"], dtype=np.float64) for a in res_atoms]
            centroid = np.mean(all_res_pts, axis=0)
            bead_coords.append(np.mean(p_pts, axis=0) if p_pts else centroid)
            bead_types.append("RNA_P")
            bead_coords.append(np.mean(sug_pts, axis=0) if sug_pts else centroid)
            bead_types.append("RNA_SUGAR")
            bead_coords.append(np.mean(base_pts, axis=0) if base_pts else centroid)
            bead_types.append("RNA_BASE")

    return np.vstack(bead_coords), bead_types


def compute_inference_coarse_debye(
    atoms: Sequence[Dict[str, Any]],
    q_grid: np.ndarray,
    block_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute inference-side reduced coarse Debye curve (zero hydration, no Cromer-Mann).

    Returns (I_coarse[n_q], coarse_bead_coords[M, 3]).
    """
    q = _require_1d_float_array(q_grid, "q_grid", allow_zero=True)
    bead_coords, bead_types = coarsen_rnp_atoms(atoms)
    n_q = q.size
    n_beads = bead_coords.shape[0]
    ff = np.empty((n_q, n_beads), dtype=np.float64)
    for b_idx, btype in enumerate(bead_types):
        z_eff, r_eff = COARSE_BEAD_PARAMS[btype]
        ff[:, b_idx] = float(z_eff) * np.exp(-0.25 * (q ** 2) * (float(r_eff) ** 2))
    curve = compute_debye_chunked_from_scatterers(
        coords=bead_coords,
        form_factors=ff,
        q_grid=q,
        block_size=block_size,
    )
    return curve, bead_coords


# ---------------------------------------------------------------------------
# Proper-SE(3) Kabsch RMSD (Det(R) = +1 Strictly Enforced; Detects Enantiomorphs!)
# ---------------------------------------------------------------------------
def proper_se3_kabsch_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Compute minimum RMSD under proper rigid SE(3) motions (det(R) = +1 ONLY).

    Enantiomorph mirror pairs of a chiral 3D structure cannot be aligned by a
    proper rotation and therefore yield a strictly positive RMSD.
    """
    pa = _require_coords(coords_a, "coords_a")
    pb = _require_coords(coords_b, "coords_b")
    if pa.shape != pb.shape:
        raise ValueError("coords_a and coords_b must have identical shapes for Kabsch RMSD.")
    pa_c = pa - np.mean(pa, axis=0, keepdims=True)
    pb_c = pb - np.mean(pb, axis=0, keepdims=True)
    h_mat = pa_c.T @ pb_c
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    v_mat = vt_mat.T
    det_sign = 1.0 if float(np.linalg.det(v_mat @ u_mat.T)) >= 0.0 else -1.0
    diag = np.diag([1.0, 1.0, det_sign])
    rot = v_mat @ diag @ u_mat.T
    aligned = pa_c @ rot.T
    diff = aligned - pb_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


# ---------------------------------------------------------------------------
# Working-Block-Only Guinier Rg Estimator
# ---------------------------------------------------------------------------
def estimate_rg_working_block(
    q_work: np.ndarray,
    I_work: np.ndarray,
    sigma_work: np.ndarray,
    bg_estimate: Optional[float] = None,
) -> Optional[float]:
    """Estimate radius of gyration Rg strictly from low-q points inside q_work."""
    q = _require_1d_float_array(q_work, "q_work", allow_zero=False, strictly_increasing=True)
    I_arr = np.asarray(I_work, dtype=np.float64)
    sig_arr = np.asarray(sigma_work, dtype=np.float64)
    if I_arr.shape != q.shape or sig_arr.shape != q.shape:
        raise ValueError("Shape mismatch in estimate_rg_working_block.")
    if not (np.all(np.isfinite(I_arr)) and np.all(np.isfinite(sig_arr)) and np.all(sig_arr > 0.0)):
        return None

    # Tail background estimate strictly from upper 20% of q_work if not supplied
    if bg_estimate is None:
        tail_n = max(3, q.size // 5)
        bg = float(np.median(I_arr[-tail_n:]))
    else:
        bg = float(bg_estimate)

    I_corr = I_arr - bg
    low_n = min(max(5, q.size // 4), q.size)
    pos_mask = I_corr[:low_n] > (1.5 * sig_arr[:low_n])
    if int(np.sum(pos_mask)) < 3:
        return None

    q_sub = q[:low_n][pos_mask]
    y_sub = np.log(I_corr[:low_n][pos_mask])
    w_sub = (I_corr[:low_n][pos_mask] / sig_arr[:low_n][pos_mask]) ** 2
    w_sub = np.clip(w_sub, 1e-6, 1e12)

    # Weighted linear fit: y = a + b * q^2, Rg^2 = -3 * b
    x = q_sub ** 2
    w_sum = float(np.sum(w_sub))
    x_bar = float(np.sum(w_sub * x) / w_sum)
    y_bar = float(np.sum(w_sub * y_sub) / w_sum)
    denom = float(np.sum(w_sub * (x - x_bar) ** 2))
    if denom <= 1e-18:
        return None
    slope = float(np.sum(w_sub * (x - x_bar) * (y_sub - y_bar)) / denom)
    if slope >= 0.0:
        return None
    rg = math.sqrt(-3.0 * slope)

    # One Guinier-range refinement (q * Rg <= 1.35) strictly inside q_work
    guin_mask = (q * rg <= 1.35) & (I_corr > 1.5 * sig_arr)
    if int(np.sum(guin_mask)) >= 3:
        q_g = q[guin_mask]
        y_g = np.log(I_corr[guin_mask])
        w_g = np.clip((I_corr[guin_mask] / sig_arr[guin_mask]) ** 2, 1e-6, 1e12)
        w_s = float(np.sum(w_g))
        xg = q_g ** 2
        xb = float(np.sum(w_g * xg) / w_s)
        yb = float(np.sum(w_g * y_g) / w_s)
        den = float(np.sum(w_g * (xg - xb) ** 2))
        if den > 1e-18:
            sl = float(np.sum(w_g * (xg - xb) * (y_g - yb)) / den)
            if sl < 0.0:
                rg = math.sqrt(-3.0 * sl)
    return float(rg)


# ---------------------------------------------------------------------------
# Strictly q_work-Only SAXS Scorer + Identifiability & Alias Guard
# ---------------------------------------------------------------------------
def score_saxs_working_block(
    q_work: np.ndarray,
    I_work: np.ndarray,
    sigma_work: np.ndarray,
    candidate_ids: Sequence[str],
    candidate_coarse_curves: Sequence[np.ndarray],
    candidate_coarse_coords: Optional[Sequence[np.ndarray]] = None,
    candidate_loc_scores: Optional[Sequence[float]] = None,
    cov_work: Optional[np.ndarray] = None,
    scale_bounds: Tuple[float, float] = (1e-4, 1e4),
    max_cov_cond: float = 1e8,
    null_bg_snr_threshold: float = 4.0,
    alias_delta_chi2_threshold: float = 6.0,
    alias_rmsd_threshold_a: float = 3.5,
    loc_weak_window: float = 3.0,
    min_projected_sv: float = 2.0,
) -> Dict[str, Any]:
    """Score candidate coarse Debye curves STRICTLY inside `q_work`.

    Performs:
      1. Numeric & covariance SPD / condition-number fail-closed checks.
      2. Pure-background / null-signal rejection strictly on `q_work`.
      3. Working-block-only Guinier Rg estimation.
      4. Working-block-only whitening + linear projection out of [scale, bg]
         with physical scale-boundary rejection.
      5. Projected singular-value identifiability check in the localization-weak
         subspace + proper-SE(3) Kabsch RMSD distant-alias / enantiomorph check.

    Returns dict with explicit `status` in:
      {"SCORED", "AMBIGUOUS_ALIAS", "UNIDENTIFIABLE_NULL", "INVALID_NUMERIC"}.
    """
    cid_list = [str(c) for c in candidate_ids]
    n_cand = len(cid_list)
    if n_cand == 0 or len(candidate_coarse_curves) != n_cand:
        raise ValueError("candidate_ids and candidate_coarse_curves must be non-empty and equal length.")
    if len(set(cid_list)) != n_cand:
        raise ValueError("candidate_ids must be unique.")
    if candidate_coarse_coords is not None and len(candidate_coarse_coords) != n_cand:
        raise ValueError("candidate_coarse_coords length must match candidate_ids.")
    if candidate_loc_scores is not None and len(candidate_loc_scores) != n_cand:
        raise ValueError("candidate_loc_scores length must match candidate_ids.")

    def _fail_result(status: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": status,
            "reason": reason,
            "scores": {cid: 0.0 for cid in cid_list},
            "chi2": {},
            "fitted_scales": {},
            "fitted_backgrounds": {},
            "rg_work_obs": None,
            "projected_sv_top": 0.0,
            "alias_candidates": [],
            "top_candidate_id": None,
        }
        if extra:
            payload.update(extra)
        return payload

    # 1. Numeric fail-closed validation
    q = np.asarray(q_work, dtype=np.float64)
    y_raw = np.asarray(I_work, dtype=np.float64)
    sig = np.asarray(sigma_work, dtype=np.float64)
    if q.ndim != 1 or y_raw.ndim != 1 or sig.ndim != 1:
        return _fail_result("INVALID_NUMERIC", "NON_1D_WORKING_ARRAY")
    if q.size < 6 or y_raw.size != q.size or sig.size != q.size:
        return _fail_result("INVALID_NUMERIC", "SHAPE_MISMATCH_OR_TOO_SHORT")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(y_raw)) and np.all(np.isfinite(sig))):
        return _fail_result("INVALID_NUMERIC", "NON_FINITE_WORKING_INPUT")
    if np.any(q <= 0.0) or np.any(np.diff(q) <= 0.0) or np.any(sig <= 0.0):
        return _fail_result("INVALID_NUMERIC", "INVALID_Q_OR_NONPOSITIVE_SIGMA")

    curves = []
    for c in candidate_coarse_curves:
        arr = np.asarray(c, dtype=np.float64)
        if arr.shape != q.shape or not np.all(np.isfinite(arr)):
            return _fail_result("INVALID_NUMERIC", "NON_FINITE_OR_MISMATCHED_CANDIDATE_CURVE")
        if np.any(arr < 0.0) or float(np.max(arr) - np.min(arr)) <= 1e-15:
            return _fail_result("INVALID_NUMERIC", "DEGENERATE_CANDIDATE_CURVE")
        curves.append(arr)

    # Construct whitening transform W = L^{-1} strictly on q_work
    if cov_work is not None:
        cov = np.asarray(cov_work, dtype=np.float64)
        if cov.ndim != 2 or cov.shape != (q.size, q.size) or not np.all(np.isfinite(cov)):
            return _fail_result("INVALID_NUMERIC", "INVALID_COV_SHAPE_OR_NONFINITE")
        if float(np.max(np.abs(cov - cov.T))) > 1e-8 * max(1.0, float(np.max(np.abs(cov)))):
            return _fail_result("INVALID_NUMERIC", "ASYMMETRIC_COVARIANCE")
        cov_sym = 0.5 * (cov + cov.T)
        eigvals = np.linalg.eigvalsh(cov_sym)
        if float(eigvals[0]) <= 1e-15:
            return _fail_result("INVALID_NUMERIC", "SINGULAR_OR_NON_PSD_COVARIANCE")
        cond = float(eigvals[-1] / eigvals[0])
        if (not math.isfinite(cond)) or cond > max_cov_cond:
            return _fail_result("INVALID_NUMERIC", "ILL_CONDITIONED_COVARIANCE")
        try:
            chol = np.linalg.cholesky(cov_sym)
        except np.linalg.LinAlgError:
            return _fail_result("INVALID_NUMERIC", "CHOLESKY_FAILURE")
        w_mat = np.linalg.inv(chol)
    else:
        w_mat = np.diag(1.0 / sig)

    y_w = w_mat @ y_raw
    ones_w = w_mat @ np.ones_like(q)
    ones_norm_sq = float(ones_w @ ones_w)
    if ones_norm_sq <= 1e-18:
        return _fail_result("INVALID_NUMERIC", "DEGENERATE_WHITENED_CONSTANT")
    ones_unit = ones_w / math.sqrt(ones_norm_sq)

    # 2. Pure-background / null-signal rejection strictly on q_work
    y_perp = y_w - float(ones_unit @ y_w) * ones_unit
    chi2_flat_bg = float(y_perp @ y_perp)
    dof_bg = max(1, q.size - 1)
    # Also check positive low-q over high-q macromolecular scattering slope
    n_edge = max(3, q.size // 5)
    low_mean = float(np.mean(y_raw[:n_edge]))
    high_mean = float(np.mean(y_raw[-n_edge:]))
    edge_se = float(math.sqrt(np.mean(sig[:n_edge] ** 2) / n_edge + np.mean(sig[-n_edge:] ** 2) / n_edge))
    low_high_z = (low_mean - high_mean) / max(edge_se, 1e-15)
    # Standardized excess chi2 over flat background noise expectation (E=dof, SD=sqrt(2*dof))
    bg_z = (chi2_flat_bg - dof_bg) / math.sqrt(2.0 * dof_bg)
    if bg_z < null_bg_snr_threshold or low_high_z < 2.5:
        return _fail_result(
            "UNIDENTIFIABLE_NULL",
            "PURE_BACKGROUND_OR_INSUFFICIENT_SIGNAL",
            {"bg_z": float(bg_z), "low_high_z": float(low_high_z)},
        )

    # 3. Working-block-only Guinier Rg estimation
    rg_work_obs = estimate_rg_working_block(q, y_raw, sig)

    # 4. Working-block-only linear projection out of [scale, background]
    chi2_map: Dict[str, float] = {}
    scale_map: Dict[str, float] = {}
    bg_map: Dict[str, float] = {}
    fitted_perp_profiles: Dict[str, np.ndarray] = {}

    c_min, c_max = float(scale_bounds[0]), float(scale_bounds[1])
    if c_min <= 0.0 or c_max <= c_min:
        raise ValueError("scale_bounds must satisfy 0 < c_min < c_max.")

    for cid, m_curve in zip(cid_list, curves):
        m_w = w_mat @ m_curve
        m_perp = m_w - float(ones_unit @ m_w) * ones_unit
        m_perp_norm_sq = float(m_perp @ m_perp)
        if m_perp_norm_sq <= 1e-18:
            return _fail_result("INVALID_NUMERIC", f"FLAT_CANDIDATE_MODEL_{cid}")

        # Exact closed-form whitened OLS for y_w ~ c * m_w + b * ones_w
        c_hat = float((m_perp @ y_perp) / m_perp_norm_sq)
        b_hat = float((ones_unit @ (y_w - c_hat * m_w)) / math.sqrt(ones_norm_sq))
        resid = y_w - c_hat * m_w - b_hat * ones_w
        chi2_val = float(resid @ resid)

        chi2_map[cid] = chi2_val
        scale_map[cid] = c_hat
        bg_map[cid] = b_hat
        fitted_perp_profiles[cid] = c_hat * m_perp

    # Identify best SAXS candidate and enforce physical scale boundary
    best_cid = min(cid_list, key=lambda c: (chi2_map[c], c))
    best_scale = scale_map[best_cid]
    # Check both strict positivity and pre-locked scale bounds
    if (not math.isfinite(best_scale)) or best_scale <= c_min or best_scale >= c_max:
        return _fail_result(
            "INVALID_NUMERIC",
            "SCALE_BOUNDARY_VIOLATION",
            {
                "chi2": chi2_map,
                "fitted_scales": scale_map,
                "fitted_backgrounds": bg_map,
                "rg_work_obs": rg_work_obs,
            },
        )

    # 5. Projected singular-value identifiability in localization-weak subspace + distant-alias check
    if candidate_loc_scores is not None:
        loc_arr = np.asarray(candidate_loc_scores, dtype=np.float64)
        max_loc = float(np.max(loc_arr))
        weak_indices = [i for i, val in enumerate(loc_arr) if (max_loc - float(val)) <= loc_weak_window]
        if not weak_indices:
            weak_indices = list(range(n_cand))
    else:
        weak_indices = list(range(n_cand))

    weak_cids = [cid_list[i] for i in weak_indices]
    best_weak_cid = min(weak_cids, key=lambda c: (chi2_map[c], c))
    best_weak_chi2 = chi2_map[best_weak_cid]
    best_weak_idx = cid_list.index(best_weak_cid)

    # Singular-value identifiability of whitened background-projected differences
    if len(weak_cids) >= 2:
        ref_prof = fitted_perp_profiles[best_weak_cid]
        diff_cols = [fitted_perp_profiles[c] - ref_prof for c in weak_cids if c != best_weak_cid]
        diff_mat = np.column_stack(diff_cols)
        svals = np.linalg.svd(diff_mat, compute_uv=False)
        projected_sv_top = float(svals[0]) if svals.size > 0 else 0.0
    else:
        projected_sv_top = 0.0

    # Distant-alias & enantiomorph check among near-tied candidates in weak subspace
    alias_candidates: List[str] = [best_weak_cid]
    for idx in weak_indices:
        cid = cid_list[idx]
        if cid == best_weak_cid:
            continue
        delta_chi2 = chi2_map[cid] - best_weak_chi2
        if delta_chi2 < alias_delta_chi2_threshold:
            is_distant = True
            if candidate_coarse_coords is not None:
                rmsd = proper_se3_kabsch_rmsd(
                    candidate_coarse_coords[best_weak_idx],
                    candidate_coarse_coords[idx],
                )
                is_distant = rmsd >= alias_rmsd_threshold_a
            if is_distant:
                alias_candidates.append(cid)

    if len(alias_candidates) >= 2:
        return {
            "status": "AMBIGUOUS_ALIAS",
            "reason": "DISTANT_ALIAS_OR_ENANTIOMORPH_UNRESOLVED",
            "scores": {cid: 0.0 for cid in cid_list},
            "chi2": chi2_map,
            "fitted_scales": scale_map,
            "fitted_backgrounds": bg_map,
            "rg_work_obs": rg_work_obs,
            "projected_sv_top": projected_sv_top,
            "alias_candidates": sorted(alias_candidates),
            "top_candidate_id": None,
        }

    # Check if multi-candidate weak subspace has collapsed SAXS identifiability
    if len(weak_cids) >= 2 and projected_sv_top < min_projected_sv:
        any_distant = False
        if candidate_coarse_coords is not None:
            for idx in weak_indices:
                if idx == best_weak_idx:
                    continue
                if proper_se3_kabsch_rmsd(candidate_coarse_coords[best_weak_idx], candidate_coarse_coords[idx]) >= alias_rmsd_threshold_a:
                    any_distant = True
                    break
        else:
            any_distant = True
        if any_distant:
            return {
                "status": "AMBIGUOUS_ALIAS",
                "reason": "LOW_PROJECTED_SINGULAR_VALUE_IN_WEAK_SUBSPACE",
                "scores": {cid: 0.0 for cid in cid_list},
                "chi2": chi2_map,
                "fitted_scales": scale_map,
                "fitted_backgrounds": bg_map,
                "rg_work_obs": rg_work_obs,
                "projected_sv_top": projected_sv_top,
                "alias_candidates": sorted(weak_cids),
                "top_candidate_id": None,
            }

    # Convert reduced chi2 to bounded relative log-likelihood scores (shifted so max=0)
    dof = max(1, q.size - 2)
    raw_ll = {cid: -0.5 * (chi2_map[cid] / float(dof)) for cid in cid_list}
    max_ll = max(raw_ll.values())
    scores = {cid: float(raw_ll[cid] - max_ll) for cid in cid_list}

    return {
        "status": "SCORED",
        "reason": "OK",
        "scores": scores,
        "chi2": chi2_map,
        "fitted_scales": scale_map,
        "fitted_backgrounds": bg_map,
        "rg_work_obs": rg_work_obs,
        "projected_sv_top": projected_sv_top,
        "alias_candidates": [],
        "top_candidate_id": best_cid,
    }
