#!/usr/bin/env python3
"""Track 1: Diffusion-Time Physics Steering for Raw Protenix-v2 RNP Co-Folding (Zero RNA MSA).

Pure runtime inference-time steering of `Raw protenix-v2.pt` (`use_rna_msa = False`,
deterministic FP32, `TF32 = False`) with ZERO weight retraining and ZERO modifications to
installed Protenix packages or frozen benchmark files.

Hook architecture:
  Wraps `v2.diffusion_module` in `PhysicsSteeredDenoiseWrapper` and passes it directly as
  `denoise_net=` into unmodified `protenix.model.generator.sample_diffusion(...)` (exact
  zero-mutation runtime wrapper pattern matching Card #5 `DirectX0GuidedDenoiseWrapperV3`).
  During the configurable second half of the 200-step reverse diffusion loop
  (`--t-start-frac 0.50 --t-end-frac 0.95`, i.e., steps 100..190 / 200, when monomer folds
  have formed while pockets and RNA loops remain flexible for apo -> holo induced fit,
  leaving final steps 190..199 for pure unmodified Protenix-v2 local geometry refinement),
  computes differentiable physics gradients w.r.t. `x_0_hat` with smooth cosine windowing,
  per-atom RMS gradient normalization, and strict per-atom L2 step cap (`--max-step-A 0.35`).

Differentiable physics & optional restraint kernels (all SE(3)-invariant, autograd-exact):
  1. `elec`      : Groove-preserving screened Debye-Huckel electrostatics
                   (ARG/LYS=+1, HIS=+0.25, ASP/GLU=-1 vs RNA P/OP1/OP2=-1; exp(-r/8)/sqrt(r^2+9))
  2. `pi`        : Aromatic (PHE/TYR/TRP/HIS) + Arg cation-pi base stacking (4.4 +/- 1.1 A)
  3. `hb`        : Polar N/O H-bond (3.4 +/- 0.8 A) + surface groove CA-backbone contact (6.0 +/- 1.8 A)
  4. `clash`     : Soft inter-molecular heavy-atom clash prevention (d < 2.4 A + steeper < 1.8 A wall)
  5. `o3p_guard` : Flat-bottom covalent RNA O3'-P bond guard ([1.50, 1.68] A -> strictly <= 1.75 A)
  6. `rfm_bp`    : Optional zero-MSA RFMcoFold-v4 2D stem guidance (C1'-C1' in [9.6, 11.6] A on p_cww >= 0.50)
  7. `loose_xl`  : Optional 1 or 2 realistic loose crosslinks (<= 12.0 A upper bound)
  8. `noisy_saxs`: Optional 3% Gaussian-noise SAXS (1.12x scale + 0.003 offset) with exact
                   closed-form differentiable (a, b) nuisance projection (identical to Exp 7)
  9. `c2_sym`    : Optional SE(3)-invariant C2 distance-matrix symmetry restraint (e.g., 9V7X 2P/2R)

Arms:
  - `baseline`          : Unmodified Raw protenix-v2.pt (zero steering, bitwise identical)
  - `S0_blind_phys`     : 100% blind physics (elec + pi + hb + clash + o3p_guard [+ c2_sym])
  - `S1_phys_rfm2d`     : S0 + zero-MSA RFMcoFold-v4 2D stem guidance (still 100% blind)
  - `S2_phys_rfm_1xl_ns`: S1 + 1 loose XL (<=12 A) + 3% noisy SAXS
  - `S3_phys_rfm_2xl_ns`: S1 + 2 loose XLs (<=12 A) + 3% noisy SAXS
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Workspace & Pinned Read-Only Paths (STRICTLY ZERO SEALED BENCHMARKS!)
# -----------------------------------------------------------------------------
WORKSPACE_ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = WORKSPACE_ROOT / "Protenix"
PROTENIX_CKPT = PROTENIX_ROOT / "checkpoint" / "protenix-v2.pt"
PROTENIX_CCD_ROOT = (
    WORKSPACE_ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab" / "protenix_ccd_root"
)

RFM_EXEC = WORKSPACE_ROOT / "RFM_rnp_exec"
CARD5_DIR = RFM_EXEC / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = RFM_EXEC / "phase5_card6_multifam_rnamsa_localrel"
SCI_DIR = RFM_EXEC / "phase7_science_exploration"
RFM_2D_CACHE = SCI_DIR / "rfm_2d_cache"
TRACK1_DIR = SCI_DIR / "track1_diffusion_steering"
DEFAULT_OUT_DIR = TRACK1_DIR / "out"

ARMS = (
    "baseline",
    "S0_blind_phys",
    "S1_phys_rfm2d",
    "S2_phys_rfm_1xl_ns",
    "S3_phys_rfm_2xl_ns",
)

# Exact residue formal-charge distribution:
#   ARG = +1.0 (NH1 +0.5, NH2 +0.5), LYS = +1.0 (NZ +1.0), HIS = +0.25 (ND1 +0.125, NE2 +0.125),
#   ASP = -1.0 (OD1 -0.5, OD2 -0.5), GLU = -1.0 (OE1 -0.5, OE2 -0.5)
PROT_FORMAL_CHARGE: Dict[Tuple[str, str], float] = {
    ("ARG", "NH1"): +0.5,
    ("ARG", "NH2"): +0.5,
    ("LYS", "NZ"): +1.0,
    ("HIS", "ND1"): +0.125,
    ("HIS", "NE2"): +0.125,
    ("ASP", "OD1"): -0.5,
    ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5,
    ("GLU", "OE2"): -0.5,
}

# RNA phosphate formal charge: P=-0.2, OP1=-0.4, OP2=-0.4 -> exact -1.0 per nucleotide phosphate!
RNA_PHOS_CHARGE: Dict[str, float] = {
    "P": -0.2,
    "OP1": -0.4,
    "OP2": -0.4,
    "O1P": -0.4,
    "O2P": -0.4,
}

PROT_PI_ATOMS: Dict[str, frozenset[str]] = {
    "PHE": frozenset({"CG", "CZ", "CE1", "CD2"}),
    "TYR": frozenset({"CG", "CZ", "CE1", "CD2"}),
    "TRP": frozenset({"CG", "CZ2", "CZ3", "CE2", "CD2", "NE1"}),
    "HIS": frozenset({"CG", "CE1", "CD2", "NE2"}),
    "ARG": frozenset({"CZ", "NH1", "NH2"}),
}
RNA_BASE_PI_ATOMS = frozenset({"N1", "C4", "C6", "N9", "C8"})
RNA_BB_ATOMS = frozenset({"P", "C4'", "C1'"})
RNA_SAXS_ATOMS = frozenset({"P", "C1'"})

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}
PROT_RES_SET = frozenset(AA3TO1.keys())
RNA_RES_SET = frozenset({"A", "C", "G", "U", "DA", "DC", "DG", "DT", "RA", "RC", "RG", "RU"})

MODEL_ENTRY_NON_MSA_KEYS = (
    "token_index", "residue_index", "asym_id", "entity_id", "sym_id", "restype", "token_bonds",
    "ref_pos", "ref_mask", "ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid",
    "has_frame", "frame_atom_index", "atom_to_token_idx", "atom_to_tokatom_idx",
    "is_protein", "is_ligand", "is_dna", "is_rna", "mol_id",
    "pae_rep_atom_mask", "plddt_m_rep_atom_mask", "distogram_rep_atom_mask",
    "template_restype", "template_all_atom_mask", "template_all_atom_positions",
)
MODEL_ENTRY_MSA_KEYS = ("msa", "deletion_value", "has_deletion", "profile", "deletion_mean")
MODEL_ENTRY_ALL_KEYS = MODEL_ENTRY_NON_MSA_KEYS + MODEL_ENTRY_MSA_KEYS

LOCKED_TRUNK_SEED = 20261230
LOCKED_EXPECTED_MSA_CUTOFF = 16384


# =============================================================================
# 1. NUMERICALLY SAFE DIFFERENTIABLE MATH HELPERS
# =============================================================================
def _huber_relu(excess: torch.Tensor, delta: float = 4.0) -> torch.Tensor:
    """Smooth C^1 quadratic-to-linear penalty on positive excess `relu(v)` (zero gradient explosion)."""
    pos = F.relu(excess)
    return torch.where(pos <= delta, 0.5 * pos * pos, delta * (pos - 0.5 * delta))


def _safe_cdist(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable pairwise Euclidean distance `sqrt(||a-b||^2 + eps)` with smooth non-NaN grads at d=0."""
    # a: [B, M, 3], b: [B, N, 3] -> [B, M, N]
    diff = a.unsqueeze(-2) - b.unsqueeze(-3)
    return torch.sqrt(torch.sum(diff * diff, dim=-1) + eps)


def _safe_sinc(qr: torch.Tensor) -> torch.Tensor:
    """Exact smooth `sin(x)/x` with Taylor branch for `|x| < 1e-3` and NaN-free backward pass."""
    small = qr.abs() < 1e-3
    qr_safe = torch.where(small, torch.ones_like(qr), qr)
    return torch.where(small, 1.0 - (qr * qr) / 6.0, torch.sin(qr_safe) / qr_safe)


def cosine_window_envelope(step_i: int, start_step: int, end_step: int, ramp_frac: float = 0.10) -> float:
    """Smooth `[0, 1]` cosine turn-on / turn-off window over `[start_step, end_step)`."""
    if step_i < start_step or step_i >= end_step or end_step <= start_step:
        return 0.0
    span = float(end_step - start_step)
    u = (float(step_i - start_step) + 0.5) / span  # strictly in (0, 1)
    r = max(1e-6, float(ramp_frac))
    w = 1.0
    if u < r:
        w = min(w, 0.5 * (1.0 - math.cos(math.pi * (u / r))))
    if u > (1.0 - r):
        w = min(w, 0.5 * (1.0 - math.cos(math.pi * ((1.0 - u) / r))))
    return float(max(0.0, min(1.0, w)))


def deterministic_seed_from_str(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little")


# =============================================================================
# 2. ATOM TOPOLOGY INDEXING, RFM 2D LOADING, SAXS & GEOMETRY AUDITORS
# =============================================================================
@dataclass
class SteeringWeights:
    elec: float = 1.0
    pi: float = 1.0
    hb: float = 1.0
    clash: float = 15.0
    o3p_guard: float = 30.0
    rfm_bp: float = 8.0
    loose_xl: float = 35.0
    noisy_saxs: float = 2500.0
    c2_sym: float = 25.0


@dataclass
class SteeringContext:
    """Pre-indexed atom subsets & restraints for fast differentiable physics steering."""

    n_atoms: int
    # Electrostatics
    p_chg_idx: np.ndarray
    p_chg_q: np.ndarray
    r_phos_idx: np.ndarray
    r_phos_q: np.ndarray
    # Aromatic + Arg cation-pi stacking
    p_pi_idx: np.ndarray
    r_base_idx: np.ndarray
    # Polar H-bond + surface groove contact attraction
    p_pol_idx: np.ndarray
    r_pol_idx: np.ndarray
    p_ca_idx: np.ndarray
    r_bb_idx: np.ndarray
    # Inter-molecular clash blocks: list of (idx_a, idx_b) distinct-chain pairs
    # Always includes (all_prot, all_rna), plus inter-chain (prot_i, prot_j) & (rna_i, rna_j)
    p_all_idx: np.ndarray
    r_all_idx: np.ndarray
    extra_inter_chain_pairs: List[Tuple[np.ndarray, np.ndarray]]
    # Covalent RNA O3'-P consecutive bonds [(o3_idx, p_idx), ...]
    o3p_pairs: np.ndarray
    # Optional zero-MSA RFMcoFold-v4 2D C1'-C1' base-pair restraints
    rfm_c1p_pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    rfm_pair_weights: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    # Optional loose crosslink upper-bound pairs [(prot_idx, rna_idx), ...]
    xl_pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    xl_bound_A: float = 12.0
    # Optional realistic 3% noisy SAXS curve & bead indices
    saxs_p_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    saxs_r_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    saxs_q: np.ndarray = field(default_factory=lambda: np.linspace(0.01, 0.30, 30, dtype=np.float32))
    obs_saxs_I_noisy: Optional[np.ndarray] = None
    # Optional C2 symmetry bead indices for 2P/2R homodimers (prot A, prot B, rna C, rna D)
    c2_prot_a_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    c2_prot_b_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    c2_rna_c_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    c2_rna_d_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    # Metadata for telemetry
    meta: Dict[str, Any] = field(default_factory=dict)


def normalize_atom_meta(atom_meta: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """Normalize atom metadata dict from either cached `pred` or live Protenix `atom_array`."""
    chain = np.array([str(x).strip() for x in atom_meta["chain"]], dtype=object)
    res_id = np.asarray(atom_meta["res_id"], dtype=np.int32)
    res_name = np.array([str(x).strip().upper() for x in atom_meta["res_name"]], dtype=object)
    atom_name = np.array([str(x).strip().upper() for x in atom_meta["atom_name"]], dtype=object)
    element = np.array([str(x).strip().upper() for x in atom_meta["element"]], dtype=object)
    is_prot = np.asarray(atom_meta["is_prot"], dtype=bool)
    is_rna = np.asarray(atom_meta["is_rna"], dtype=bool)
    n = len(chain)
    assert len(res_id) == n and len(res_name) == n and len(atom_name) == n
    assert len(element) == n and len(is_prot) == n and len(is_rna) == n
    return {
        "chain": chain,
        "res_id": res_id,
        "res_name": res_name,
        "atom_name": atom_name,
        "element": element,
        "is_prot": is_prot,
        "is_rna": is_rna,
    }


def extract_o3p_bond_pairs(meta: Mapping[str, np.ndarray]) -> np.ndarray:
    """Find every intra-chain consecutive RNA covalent `(O3'_r, P_{r+1})` atom-index pair."""
    o3_lut: Dict[Tuple[str, int], int] = {}
    p_lut: Dict[Tuple[str, int], int] = {}
    for i in range(len(meta["chain"])):
        if not meta["is_rna"][i]:
            continue
        ch = str(meta["chain"][i])
        rid = int(meta["res_id"][i])
        an = str(meta["atom_name"][i])
        if an == "O3'":
            o3_lut[(ch, rid)] = i
        elif an == "P":
            p_lut[(ch, rid)] = i
    pairs: List[Tuple[int, int]] = []
    for (ch, rid), o3_i in sorted(o3_lut.items()):
        p_j = p_lut.get((ch, rid + 1))
        if p_j is not None:
            pairs.append((o3_i, p_j))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2) if pairs else np.zeros((0, 2), dtype=np.int64)


def load_rfm2d_c1p_pairs(
    rfm_npz_path: Path,
    meta: Mapping[str, np.ndarray],
    *,
    p_min: float = 0.50,
    greedy_one_to_one: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load zero-MSA `RFMcoFold-v4` 2D `p_cww` probabilities and map `p_cww >= p_min` pairs to live `C1'` indices."""
    if not rfm_npz_path.is_file():
        raise FileNotFoundError(f"RFM 2D cache not found: {rfm_npz_path}")
    z = np.load(rfm_npz_path, allow_pickle=True)
    p_cww = np.asarray(z["p_cww"], dtype=np.float32)
    chains_info = json.loads(str(z["chains_json"]))

    # Map (chain_id, res_id) -> live C1' atom index
    c1_lut: Dict[Tuple[str, int], int] = {}
    for i in range(len(meta["chain"])):
        if meta["is_rna"][i] and str(meta["atom_name"][i]) == "C1'":
            c1_lut[(str(meta["chain"][i]), int(meta["res_id"][i]))] = i

    flat_keys: List[Tuple[str, int]] = []
    flat_chain: List[str] = []
    for ch in chains_info:
        cid = str(ch["id"]).strip()
        for rid in ch["res_ids"]:
            flat_keys.append((cid, int(rid)))
            flat_chain.append(cid)
    L = len(flat_keys)
    assert p_cww.shape == (L, L), f"RFM p_cww shape {p_cww.shape} != ({L}, {L})"

    # Fallback if chain IDs were renamed (match ordered RNA chains by length)
    n_found = sum(1 for k in flat_keys if k in c1_lut)
    if n_found == 0:
        live_rna_chains: List[Tuple[str, List[int]]] = []
        seen_c: Dict[str, List[int]] = {}
        c_order: List[str] = []
        for i in range(len(meta["chain"])):
            if meta["is_rna"][i] and str(meta["atom_name"][i]) == "C1'":
                cid = str(meta["chain"][i])
                if cid not in seen_c:
                    seen_c[cid] = []
                    c_order.append(cid)
                seen_c[cid].append(int(meta["res_id"][i]))
        for cid in c_order:
            live_rna_chains.append((cid, sorted(seen_c[cid])))
        if len(live_rna_chains) == len(chains_info):
            flat_keys = []
            flat_chain = []
            for (lcid, lrids), ch in zip(live_rna_chains, chains_info):
                assert len(lrids) == len(ch["res_ids"]), "RNA chain length mismatch vs RFM cache"
                for rid in lrids:
                    flat_keys.append((lcid, int(rid)))
                    flat_chain.append(lcid)

    cands: List[Tuple[float, int, int]] = []
    for i in range(L):
        for j in range(i + 1, L):
            # Intra-chain requires |j - i| >= 4; inter-chain allows any (i, j)
            if flat_chain[i] == flat_chain[j] and (j - i) < 4:
                continue
            pv = float(p_cww[i, j])
            if pv >= float(p_min):
                cands.append((pv, i, j))
    cands.sort(reverse=True)

    used: set[int] = set()
    pairs: List[Tuple[int, int]] = []
    weights: List[float] = []
    for pv, i, j in cands:
        if greedy_one_to_one and (i in used or j in used):
            continue
        ai = c1_lut.get(flat_keys[i])
        aj = c1_lut.get(flat_keys[j])
        if ai is None or aj is None:
            continue
        pairs.append((ai, aj))
        weights.append(pv)
        if greedy_one_to_one:
            used.add(i)
            used.add(j)

    p_arr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2) if pairs else np.zeros((0, 2), dtype=np.int64)
    w_arr = np.asarray(weights, dtype=np.float32) if weights else np.zeros((0,), dtype=np.float32)
    info = {
        "rfm_npz": str(rfm_npz_path),
        "rna_len": L,
        "p_min": float(p_min),
        "n_pairs": int(len(p_arr)),
        "max_p": round(float(p_cww.max()) if p_cww.size else 0.0, 4),
    }
    return p_arr, w_arr, info


def compute_debye_saxs_torch(
    p_pts: torch.Tensor,
    r_pts: torch.Tensor,
    q_grid: torch.Tensor,
    *,
    w_p: float = 1.0,
    w_r: float = 2.2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fully differentiable Debye SAXS `I(q) / I(0)` for moving protein & RNA beads (`[B, Mp, 3]`, `[B, Mr, 3]`).

    Uses strict upper-triangle indices for self-terms (`p-p`, `r-r`) + exact diagonal constants
    so zero-distance self pairs NEVER pass through `sqrt` in autograd (100% NaN-free!).
    """
    B, Mp, _ = p_pts.shape
    Mr = r_pts.shape[1]
    device = p_pts.device
    dtype = p_pts.dtype
    Q = q_grid.to(device=device, dtype=dtype)

    # Upper-triangle pairwise distances for self terms (zero diagonal NaN!)
    if Mp >= 2:
        iu_p, ju_p = torch.triu_indices(Mp, Mp, offset=1, device=device)
        diff_pp = p_pts[:, iu_p, :] - p_pts[:, ju_p, :]  # [B, Ep, 3]
        d_pp = torch.sqrt(torch.sum(diff_pp * diff_pp, dim=-1) + eps)  # [B, Ep]
    else:
        d_pp = None

    if Mr >= 2:
        iu_r, ju_r = torch.triu_indices(Mr, Mr, offset=1, device=device)
        diff_rr = r_pts[:, iu_r, :] - r_pts[:, ju_r, :]  # [B, Er, 3]
        d_rr = torch.sqrt(torch.sum(diff_rr * diff_rr, dim=-1) + eps)  # [B, Er]
    else:
        d_rr = None

    # Cross distances [B, Mp, Mr] -> flatten [B, Mp*Mr]
    if Mp > 0 and Mr > 0:
        d_pr = _safe_cdist(p_pts, r_pts, eps=eps).reshape(B, -1)
    else:
        d_pr = None

    diag_const = (w_p * w_p) * float(Mp) + (w_r * w_r) * float(Mr)
    I_cols: List[torch.Tensor] = []
    for qi in range(Q.numel()):
        qv = Q[qi]
        iq = torch.full((B,), diag_const, device=device, dtype=dtype)
        if d_pp is not None:
            iq = iq + (2.0 * w_p * w_p) * _safe_sinc(qv * d_pp).sum(dim=-1)
        if d_rr is not None:
            iq = iq + (2.0 * w_r * w_r) * _safe_sinc(qv * d_rr).sum(dim=-1)
        if d_pr is not None:
            iq = iq + (2.0 * w_p * w_r) * _safe_sinc(qv * d_pr).sum(dim=-1)
        I_cols.append(torch.clamp(iq, min=1e-6))

    I_all = torch.stack(I_cols, dim=1)  # [B, Q]
    return I_all / torch.clamp(I_all[:, :1], min=1e-6)


def saxs_nuisance_log_rmse(
    pred_I: torch.Tensor,
    obs_I_noisy: torch.Tensor,
) -> torch.Tensor:
    """Exact Exp-7 differentiable 3%-noisy SAXS log10-RMSE with closed-form optimal `(a, b)` projection."""
    obs = obs_I_noisy.to(device=pred_I.device, dtype=pred_I.dtype)
    w = 1.0 / torch.clamp(obs * obs, min=1e-8)
    s_w = w.sum()
    s_p = (w * pred_I).sum(dim=1)
    s_pp = (w * pred_I * pred_I).sum(dim=1)
    s_y = (w * obs).sum()
    s_py = (w * pred_I * obs).sum(dim=1)
    det = torch.clamp(s_pp * s_w - s_p * s_p, min=1e-12)
    a = torch.clamp((s_py * s_w - s_p * s_y) / det, min=0.1, max=10.0)
    b = torch.clamp((s_pp * s_y - s_p * s_py) / det, min=-0.05, max=0.05)
    fit_I = torch.clamp(a.unsqueeze(1) * pred_I + b.unsqueeze(1), min=1e-6)
    obs_log = torch.log10(torch.clamp(obs, min=1e-6))
    return torch.sqrt(((torch.log10(fit_I) - obs_log.unsqueeze(0)) ** 2).mean(dim=1) + 1e-10)


@torch.no_grad()
def synthesize_realistic_noisy_saxs(
    nat_p_ca_xyz: np.ndarray,
    nat_r_beads_xyz: np.ndarray,
    *,
    seed_key: str,
    noise_std: float = 0.03,
    scale_a: float = 1.12,
    offset_b: float = 0.003,
    q_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate realistic 3% Gaussian-noise SAXS curve with scale (1.12x) & offset (+0.003) nuisance (Exp 7)."""
    q_np = np.linspace(0.01, 0.30, 30, dtype=np.float32) if q_grid is None else np.asarray(q_grid, dtype=np.float32)
    p_arr = np.asarray(nat_p_ca_xyz, dtype=np.float32)
    r_arr = np.asarray(nat_r_beads_xyz, dtype=np.float32)
    if len(p_arr) > 220:
        p_arr = p_arr[:: max(1, len(p_arr) // 220)]
    if len(r_arr) > 100:
        r_arr = r_arr[:: max(1, len(r_arr) // 100)]
    p_t = torch.from_numpy(p_arr).unsqueeze(0)
    r_t = torch.from_numpy(r_arr).unsqueeze(0)
    q_t = torch.from_numpy(q_np)
    nat_I = compute_debye_saxs_torch(p_t, r_t, q_t)[0].numpy()
    rng = np.random.default_rng(deterministic_seed_from_str(seed_key))
    noise = rng.normal(0.0, float(noise_std), size=len(q_np)).astype(np.float32)
    obs_noisy = np.clip(float(scale_a) * nat_I * (1.0 + noise) + float(offset_b), 1e-5, None).astype(np.float32)
    return obs_noisy


def detect_c2_homodimer_chains(meta: Mapping[str, np.ndarray]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Detect exact 2P/2R homodimeric stoichiometry (e.g., 9V7X) and return matching `(CA_p1, CA_p2, C1'_r1, C1'_r2)`."""
    prot_chains: List[Tuple[str, List[int], List[str]]] = []
    rna_chains: List[Tuple[str, List[int], List[str]]] = []
    seen: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for i in range(len(meta["chain"])):
        ch = str(meta["chain"][i])
        if ch not in seen:
            seen[ch] = {"is_rna": bool(meta["is_rna"][i]), "ca": [], "c1": [], "seq": []}
            order.append(ch)
        an = str(meta["atom_name"][i])
        if meta["is_prot"][i] and an == "CA":
            seen[ch]["ca"].append(i)
            seen[ch]["seq"].append(str(meta["res_name"][i]))
        elif meta["is_rna"][i] and an == "C1'":
            seen[ch]["c1"].append(i)
            seen[ch]["seq"].append(str(meta["res_name"][i]))
    for ch in order:
        d = seen[ch]
        if d["is_rna"] and d["c1"]:
            rna_chains.append((ch, d["c1"], d["seq"]))
        elif (not d["is_rna"]) and d["ca"]:
            prot_chains.append((ch, d["ca"], d["seq"]))
    if len(prot_chains) == 2 and len(rna_chains) == 2:
        if prot_chains[0][2] == prot_chains[1][2] and rna_chains[0][2] == rna_chains[1][2]:
            return (
                np.asarray(prot_chains[0][1], dtype=np.int64),
                np.asarray(prot_chains[1][1], dtype=np.int64),
                np.asarray(rna_chains[0][1], dtype=np.int64),
                np.asarray(rna_chains[1][1], dtype=np.int64),
            )
    return None


def build_steering_context(
    atom_meta: Mapping[str, Any],
    *,
    rfm_npz_path: Optional[Path] = None,
    rfm_p_min: float = 0.50,
    xl_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    xl_bound_A: float = 12.0,
    obs_saxs_I_noisy: Optional[np.ndarray] = None,
    enable_c2_sym: bool = False,
) -> SteeringContext:
    """Build complete pre-indexed `SteeringContext` from normalized atom metadata."""
    meta = normalize_atom_meta(atom_meta)
    n_atoms = len(meta["chain"])
    p_all = np.where(meta["is_prot"])[0].astype(np.int64)
    r_all = np.where(meta["is_rna"])[0].astype(np.int64)

    # 1. Electrostatics indices & formal charges
    p_chg_l: List[int] = []
    p_chg_q: List[float] = []
    for i in p_all:
        q = PROT_FORMAL_CHARGE.get((str(meta["res_name"][i]), str(meta["atom_name"][i])), 0.0)
        if q != 0.0:
            p_chg_l.append(int(i))
            p_chg_q.append(float(q))

    r_phos_l: List[int] = []
    r_phos_q: List[float] = []
    for i in r_all:
        q = RNA_PHOS_CHARGE.get(str(meta["atom_name"][i]), 0.0)
        if q != 0.0:
            r_phos_l.append(int(i))
            r_phos_q.append(float(q))

    # 2. Aromatic + Arg cation-pi indices
    p_pi_l = [
        int(i) for i in p_all
        if str(meta["atom_name"][i]) in PROT_PI_ATOMS.get(str(meta["res_name"][i]), frozenset())
    ]
    r_base_l = [int(i) for i in r_all if str(meta["atom_name"][i]) in RNA_BASE_PI_ATOMS]

    # 3. Polar H-bond N/O & surface groove CA / RNA backbone indices
    p_pol_l = [int(i) for i in p_all if str(meta["element"][i]) in ("N", "O")]
    if len(p_pol_l) > 1000:
        p_pol_l = p_pol_l[:: max(1, len(p_pol_l) // 1000)]
    r_pol_l = [int(i) for i in r_all if str(meta["element"][i]) in ("N", "O")]
    if len(r_pol_l) > 300:
        r_pol_l = r_pol_l[:: max(1, len(r_pol_l) // 300)]

    p_ca_l = [int(i) for i in p_all if str(meta["atom_name"][i]) == "CA"]
    r_bb_l = [int(i) for i in r_all if str(meta["atom_name"][i]) in RNA_BB_ATOMS]
    if len(r_bb_l) < 4 and len(r_all) > 0:
        r_bb_l = r_all[:: max(1, len(r_all) // 120)].tolist()

    # 4. Extra inter-chain steric pairs (distinct protein chains & distinct RNA chains for oligomers)
    p_chains = sorted({str(meta["chain"][i]) for i in p_all})
    r_chains = sorted({str(meta["chain"][i]) for i in r_all})
    extra_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for a_i in range(len(p_chains)):
        for b_i in range(a_i + 1, len(p_chains)):
            ia = np.where(meta["is_prot"] & (meta["chain"] == p_chains[a_i]))[0].astype(np.int64)
            ib = np.where(meta["is_prot"] & (meta["chain"] == p_chains[b_i]))[0].astype(np.int64)
            extra_pairs.append((ia, ib))
    for a_i in range(len(r_chains)):
        for b_i in range(a_i + 1, len(r_chains)):
            ia = np.where(meta["is_rna"] & (meta["chain"] == r_chains[a_i]))[0].astype(np.int64)
            ib = np.where(meta["is_rna"] & (meta["chain"] == r_chains[b_i]))[0].astype(np.int64)
            extra_pairs.append((ia, ib))

    # 5. Covalent O3'-P pairs
    o3p_pairs = extract_o3p_bond_pairs(meta)

    # 6. SAXS beads (exact Exp-7 subsampling <=220 CA, <=100 P/C1')
    saxs_p = np.asarray(p_ca_l, dtype=np.int64)
    if len(saxs_p) > 220:
        saxs_p = saxs_p[:: max(1, len(saxs_p) // 220)]
    saxs_r = np.asarray([int(i) for i in r_all if str(meta["atom_name"][i]) in RNA_SAXS_ATOMS], dtype=np.int64)
    if len(saxs_r) > 100:
        saxs_r = saxs_r[:: max(1, len(saxs_r) // 100)]

    # 7. Optional RFMcoFold-v4 2D stems
    rfm_pairs = np.zeros((0, 2), dtype=np.int64)
    rfm_w = np.zeros((0,), dtype=np.float32)
    rfm_info: Dict[str, Any] = {"n_pairs": 0}
    if rfm_npz_path is not None:
        rfm_pairs, rfm_w, rfm_info = load_rfm2d_c1p_pairs(rfm_npz_path, meta, p_min=rfm_p_min)

    # 8. Optional loose crosslinks
    xl_arr = (
        np.asarray(list(xl_pairs), dtype=np.int64).reshape(-1, 2)
        if xl_pairs
        else np.zeros((0, 2), dtype=np.int64)
    )

    # 9. Optional C2 symmetry
    c2_pa = c2_pb = c2_rc = c2_rd = np.zeros((0,), dtype=np.int64)
    c2_detected = False
    if enable_c2_sym:
        c2_tup = detect_c2_homodimer_chains(meta)
        if c2_tup is not None:
            c2_pa, c2_pb, c2_rc, c2_rd = c2_tup
            c2_detected = True

    return SteeringContext(
        n_atoms=n_atoms,
        p_chg_idx=np.asarray(p_chg_l, dtype=np.int64),
        p_chg_q=np.asarray(p_chg_q, dtype=np.float32),
        r_phos_idx=np.asarray(r_phos_l, dtype=np.int64),
        r_phos_q=np.asarray(r_phos_q, dtype=np.float32),
        p_pi_idx=np.asarray(p_pi_l, dtype=np.int64),
        r_base_idx=np.asarray(r_base_l, dtype=np.int64),
        p_pol_idx=np.asarray(p_pol_l, dtype=np.int64),
        r_pol_idx=np.asarray(r_pol_l, dtype=np.int64),
        p_ca_idx=np.asarray(p_ca_l, dtype=np.int64),
        r_bb_idx=np.asarray(r_bb_l, dtype=np.int64),
        p_all_idx=p_all,
        r_all_idx=r_all,
        extra_inter_chain_pairs=extra_pairs,
        o3p_pairs=o3p_pairs,
        rfm_c1p_pairs=rfm_pairs,
        rfm_pair_weights=rfm_w,
        xl_pairs=xl_arr,
        xl_bound_A=float(xl_bound_A),
        saxs_p_idx=saxs_p,
        saxs_r_idx=saxs_r,
        obs_saxs_I_noisy=None if obs_saxs_I_noisy is None else np.asarray(obs_saxs_I_noisy, dtype=np.float32),
        c2_prot_a_idx=c2_pa,
        c2_prot_b_idx=c2_pb,
        c2_rna_c_idx=c2_rc,
        c2_rna_d_idx=c2_rd,
        meta={
            "n_atoms": n_atoms,
            "n_prot_atoms": int(len(p_all)),
            "n_rna_atoms": int(len(r_all)),
            "n_prot_chg": int(len(p_chg_l)),
            "n_rna_phos": int(len(r_phos_l)),
            "n_o3p_bonds": int(len(o3p_pairs)),
            "rfm_info": rfm_info,
            "n_xl_pairs": int(len(xl_arr)),
            "has_saxs": obs_saxs_I_noisy is not None,
            "c2_sym_active": c2_detected,
        },
    )


# =============================================================================
# 3. DIFFERENTIABLE PHYSICS ENERGY MODULE & GEOMETRY AUDITOR
# =============================================================================
class RNPDiffusionPhysicsEnergy:
    """Composable differentiable energy evaluator over `x: [B, A, 3]` (FP32 or FP64)."""

    ALL_TERMS = ("elec", "pi", "hb", "clash", "o3p_guard", "rfm_bp", "loose_xl", "noisy_saxs", "c2_sym")

    def __init__(
        self,
        ctx: SteeringContext,
        weights: Optional[SteeringWeights] = None,
        *,
        active_terms: Optional[Sequence[str]] = None,
        clash_cut_A: float = 2.4,
        clash_hard_A: float = 1.8,
        o3p_lo_A: float = 1.52,
        o3p_hi_A: float = 1.69,
        rfm_c1_lo_A: float = 9.6,
        rfm_c1_hi_A: float = 11.6,
    ) -> None:
        self.ctx = ctx
        self.weights = weights if weights is not None else SteeringWeights()
        self.active_terms = set(self.ALL_TERMS if active_terms is None else active_terms)
        self.clash_cut_A = float(clash_cut_A)
        self.clash_hard_A = float(clash_hard_A)
        self.o3p_lo_A = float(o3p_lo_A)
        self.o3p_hi_A = float(o3p_hi_A)
        self.rfm_c1_lo_A = float(rfm_c1_lo_A)
        self.rfm_c1_hi_A = float(rfm_c1_hi_A)
        self._dev_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _tensors(self, device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
        key = (str(device), str(dtype))
        if key not in self._dev_cache:
            c = self.ctx
            d: Dict[str, Any] = {
                "p_chg_idx": torch.from_numpy(c.p_chg_idx).to(device=device),
                "p_chg_q": torch.from_numpy(c.p_chg_q).to(device=device, dtype=dtype),
                "r_phos_idx": torch.from_numpy(c.r_phos_idx).to(device=device),
                "r_phos_q": torch.from_numpy(c.r_phos_q).to(device=device, dtype=dtype),
                "p_pi_idx": torch.from_numpy(c.p_pi_idx).to(device=device),
                "r_base_idx": torch.from_numpy(c.r_base_idx).to(device=device),
                "p_pol_idx": torch.from_numpy(c.p_pol_idx).to(device=device),
                "r_pol_idx": torch.from_numpy(c.r_pol_idx).to(device=device),
                "p_ca_idx": torch.from_numpy(c.p_ca_idx).to(device=device),
                "r_bb_idx": torch.from_numpy(c.r_bb_idx).to(device=device),
                "p_all_idx": torch.from_numpy(c.p_all_idx).to(device=device),
                "r_all_idx": torch.from_numpy(c.r_all_idx).to(device=device),
                "extra_pairs": [
                    (torch.from_numpy(ia).to(device=device), torch.from_numpy(ib).to(device=device))
                    for ia, ib in c.extra_inter_chain_pairs
                ],
                "o3p_pairs": torch.from_numpy(c.o3p_pairs).to(device=device),
                "rfm_pairs": torch.from_numpy(c.rfm_c1p_pairs).to(device=device),
                "rfm_w": torch.from_numpy(c.rfm_pair_weights).to(device=device, dtype=dtype),
                "xl_pairs": torch.from_numpy(c.xl_pairs).to(device=device),
                "saxs_p_idx": torch.from_numpy(c.saxs_p_idx).to(device=device),
                "saxs_r_idx": torch.from_numpy(c.saxs_r_idx).to(device=device),
                "saxs_q": torch.from_numpy(c.saxs_q).to(device=device, dtype=dtype),
                "obs_saxs": (
                    None
                    if c.obs_saxs_I_noisy is None
                    else torch.from_numpy(c.obs_saxs_I_noisy).to(device=device, dtype=dtype)
                ),
                "c2_pa": torch.from_numpy(c.c2_prot_a_idx).to(device=device),
                "c2_pb": torch.from_numpy(c.c2_prot_b_idx).to(device=device),
                "c2_rc": torch.from_numpy(c.c2_rna_c_idx).to(device=device),
                "c2_rd": torch.from_numpy(c.c2_rna_d_idx).to(device=device),
            }
            self._dev_cache[key] = d
        return self._dev_cache[key]

    def _zero_b(self, x: torch.Tensor) -> torch.Tensor:
        return x.sum(dim=(-1, -2)) * 0.0

    def energy_elec(self, x: torch.Tensor) -> torch.Tensor:
        """Groove-preserving screened Debye-Huckel electrostatics: `54 * sum(q_p * q_r * exp(-r/8)/sqrt(r^2+9))`."""
        t = self._tensors(x.device, x.dtype)
        if t["p_chg_idx"].numel() == 0 or t["r_phos_idx"].numel() == 0:
            return self._zero_b(x)
        p_xyz = x[:, t["p_chg_idx"], :]  # [B, Mp, 3]
        r_xyz = x[:, t["r_phos_idx"], :]  # [B, Mr, 3]
        d = _safe_cdist(r_xyz, p_xyz, eps=1e-6)  # [B, Mr, Mp]
        dh = torch.exp(-d / 8.0) / torch.sqrt(d * d + 9.0)
        q_prod = t["r_phos_q"].view(1, -1, 1) * t["p_chg_q"].view(1, 1, -1)
        # q_r < 0, q_p > 0 => q_prod < 0 => favorable negative energy!
        return 54.0 * (dh * q_prod).sum(dim=(1, 2))

    def energy_pi(self, x: torch.Tensor) -> torch.Tensor:
        """Aromatic (PHE/TYR/TRP/HIS) + Arg cation-pi base stacking attraction centered at 4.4 +/- 1.1 A."""
        t = self._tensors(x.device, x.dtype)
        if t["p_pi_idx"].numel() == 0 or t["r_base_idx"].numel() == 0:
            return self._zero_b(x)
        d = _safe_cdist(x[:, t["r_base_idx"], :], x[:, t["p_pi_idx"], :], eps=1e-6)
        return -1.8 * torch.exp(-0.5 * ((d - 4.4) / 1.1) ** 2).sum(dim=(1, 2))

    def energy_hb(self, x: torch.Tensor) -> torch.Tensor:
        """Polar N/O H-bond (3.4 +/- 0.8 A) + surface groove CA-RNA backbone contact attraction (6.0 +/- 1.8 A)."""
        t = self._tensors(x.device, x.dtype)
        acc = self._zero_b(x)
        if t["p_pol_idx"].numel() > 0 and t["r_pol_idx"].numel() > 0:
            d_hb = _safe_cdist(x[:, t["r_pol_idx"], :], x[:, t["p_pol_idx"], :], eps=1e-6)
            acc = acc - 0.45 * torch.exp(-0.5 * ((d_hb - 3.4) / 0.8) ** 2).sum(dim=(1, 2))
        if t["p_ca_idx"].numel() > 0 and t["r_bb_idx"].numel() > 0:
            d_gr = _safe_cdist(x[:, t["r_bb_idx"], :], x[:, t["p_ca_idx"], :], eps=1e-6)
            acc = acc - 0.35 * torch.exp(-0.5 * ((d_gr - 6.0) / 1.8) ** 2).sum(dim=(1, 2))
        return acc

    def _clash_block(self, x: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor) -> torch.Tensor:
        if idx_a.numel() == 0 or idx_b.numel() == 0:
            return self._zero_b(x)
        B = x.shape[0]
        xa_all = x[:, idx_a, :]
        xb_all = x[:, idx_b, :]
        # Active-pair pre-filter with strict safety margin (+0.25 A > clash_cut_A) for exact gradcheck!
        margin_cut = self.clash_cut_A + 0.25
        out: List[torch.Tensor] = []
        for b in range(B):
            xa = xa_all[b]
            xb = xb_all[b]
            with torch.no_grad():
                d_est = torch.cdist(xa, xb)
                pairs = torch.nonzero(d_est < margin_cut, as_tuple=False)
            if pairs.numel() == 0:
                out.append(xa.sum() * 0.0)
            else:
                diff = xa[pairs[:, 0]] - xb[pairs[:, 1]]
                dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-6)
                e_soft = 0.5 * F.relu(self.clash_cut_A - dist).pow(2)
                e_hard = 2.0 * F.relu(self.clash_hard_A - dist).pow(2)
                out.append((e_soft + e_hard).sum())
        return torch.stack(out, dim=0)

    def energy_clash(self, x: torch.Tensor) -> torch.Tensor:
        """Soft inter-molecular clash prevention (d < 2.4 A + steeper core wall < 1.8 A)."""
        t = self._tensors(x.device, x.dtype)
        acc = self._clash_block(x, t["p_all_idx"], t["r_all_idx"])
        for ia, ib in t["extra_pairs"]:
            acc = acc + self._clash_block(x, ia, ib)
        return acc

    def energy_o3p_guard(self, x: torch.Tensor) -> torch.Tensor:
        """Flat-bottom covalent RNA O3'-P bond length guard ([1.50, 1.68] A -> keeps strictly <= 1.75 A)."""
        t = self._tensors(x.device, x.dtype)
        pairs = t["o3p_pairs"]
        if pairs.numel() == 0:
            return self._zero_b(x)
        diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
        e_hi = _huber_relu(dist - self.o3p_hi_A, delta=0.5)
        e_lo = _huber_relu(self.o3p_lo_A - dist, delta=0.5)
        return (e_hi + e_lo).sum(dim=-1)

    def energy_rfm_bp(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-MSA RFMcoFold-v4 2D stem guidance: smooth C1'-C1' in [9.6, 11.6] A (10.6 +/- 1.0 A)."""
        t = self._tensors(x.device, x.dtype)
        pairs = t["rfm_pairs"]
        if pairs.numel() == 0:
            return self._zero_b(x)
        diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
        pen = _huber_relu(dist - self.rfm_c1_hi_A, delta=4.0) + _huber_relu(self.rfm_c1_lo_A - dist, delta=4.0)
        return (pen * t["rfm_w"].unsqueeze(0)).sum(dim=-1)

    def energy_loose_xl(self, x: torch.Tensor) -> torch.Tensor:
        """Realistic loose crosslink upper-bound restraint (d <= xl_bound_A = 12.0 A, smooth Huber)."""
        t = self._tensors(x.device, x.dtype)
        pairs = t["xl_pairs"]
        if pairs.numel() == 0:
            return self._zero_b(x)
        diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
        pen = _huber_relu(dist - self.ctx.xl_bound_A, delta=6.0)
        return pen.mean(dim=-1)

    def energy_noisy_saxs(self, x: torch.Tensor) -> torch.Tensor:
        """Realistic 3% Gaussian-noise SAXS log-RMSE with closed-form (a, b) nuisance projection."""
        t = self._tensors(x.device, x.dtype)
        if t["obs_saxs"] is None or t["saxs_p_idx"].numel() == 0 or t["saxs_r_idx"].numel() == 0:
            return self._zero_b(x)
        p_pts = x[:, t["saxs_p_idx"], :]
        r_pts = x[:, t["saxs_r_idx"], :]
        pred_I = compute_debye_saxs_torch(p_pts, r_pts, t["saxs_q"])
        return saxs_nuisance_log_rmse(pred_I, t["obs_saxs"])

    def energy_c2_sym(self, x: torch.Tensor) -> torch.Tensor:
        """SE(3)-invariant C2 distance-matrix symmetry restraint for 2P/2R homodimers (e.g., 9V7X)."""
        t = self._tensors(x.device, x.dtype)
        if t["c2_pa"].numel() == 0 or t["c2_rc"].numel() == 0:
            return self._zero_b(x)
        pa = x[:, t["c2_pa"], :]
        pb = x[:, t["c2_pb"], :]
        rc = x[:, t["c2_rc"], :]
        rd = x[:, t["c2_rd"], :]
        d_ac = _safe_cdist(pa, rc, eps=1e-6)
        d_bd = _safe_cdist(pb, rd, eps=1e-6)
        d_ad = _safe_cdist(pa, rd, eps=1e-6)
        d_bc = _safe_cdist(pb, rc, eps=1e-6)
        d_ab = _safe_cdist(pa, pb, eps=1e-6)
        d_cd = _safe_cdist(rc, rd, eps=1e-6)
        # Smooth Huber on distance asymmetry so large early deviations never explode
        l1 = _huber_relu((d_ac - d_bd).abs(), delta=4.0).mean(dim=(1, 2))
        l2 = _huber_relu((d_ad - d_bc).abs(), delta=4.0).mean(dim=(1, 2))
        l3 = _huber_relu((d_ab - d_ab.transpose(-1, -2)).abs(), delta=4.0).mean(dim=(1, 2))
        l4 = _huber_relu((d_cd - d_cd.transpose(-1, -2)).abs(), delta=4.0).mean(dim=(1, 2))
        return 0.25 * (l1 + l2 + l3 + l4)

    def evaluate_terms(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute weighted total energy `[B]` and raw unweighted per-term energies `[B]`."""
        raw: Dict[str, torch.Tensor] = {}
        w = self.weights
        term_specs = (
            ("elec", w.elec, self.energy_elec),
            ("pi", w.pi, self.energy_pi),
            ("hb", w.hb, self.energy_hb),
            ("clash", w.clash, self.energy_clash),
            ("o3p_guard", w.o3p_guard, self.energy_o3p_guard),
            ("rfm_bp", w.rfm_bp, self.energy_rfm_bp),
            ("loose_xl", w.loose_xl, self.energy_loose_xl),
            ("noisy_saxs", w.noisy_saxs, self.energy_noisy_saxs),
            ("c2_sym", w.c2_sym, self.energy_c2_sym),
        )
        total = self._zero_b(x)
        for name, weight, fn in term_specs:
            if name in self.active_terms and weight != 0.0:
                val = fn(x)
                raw[name] = val
                total = total + float(weight) * val
            else:
                raw[name] = self._zero_b(x)
        return total, raw

    @torch.no_grad()
    def audit_geometry(self, x: torch.Tensor) -> Dict[str, Any]:
        """Exact per-sample O3'-P bond break audit (outside [1.40, 1.75] A) and <1.5 A / <2.0 A clash counts."""
        t = self._tensors(x.device, x.dtype)
        B = x.shape[0]
        o3p_breaks_per_s: List[int] = []
        o3p_min_A: Optional[float] = None
        o3p_max_A: Optional[float] = None
        pairs = t["o3p_pairs"]
        if pairs.numel() > 0:
            diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
            dist = torch.linalg.vector_norm(diff, dim=-1)  # [B, M_o3p]
            bad = (dist > 1.75) | (dist < 1.40)
            o3p_breaks_per_s = [int(bad[b].sum().item()) for b in range(B)]
            o3p_min_A = round(float(dist.min().item()), 4)
            o3p_max_A = round(float(dist.max().item()), 4)
        else:
            o3p_breaks_per_s = [0] * B

        c15_per_s: List[int] = []
        c20_per_s: List[int] = []
        blocks = [(t["p_all_idx"], t["r_all_idx"])] + list(t["extra_pairs"])
        for b in range(B):
            c15 = 0
            c20 = 0
            for ia, ib in blocks:
                if ia.numel() == 0 or ib.numel() == 0:
                    continue
                dmat = torch.cdist(x[b, ia, :], x[b, ib, :])
                c15 += int((dmat < 1.5).sum().item())
                c20 += int((dmat < 2.0).sum().item())
            c15_per_s.append(c15)
            c20_per_s.append(c20)

        return {
            "o3p_breaks_per_sample": o3p_breaks_per_s,
            "o3p_breaks_total": int(sum(o3p_breaks_per_s)),
            "o3p_min_A": o3p_min_A,
            "o3p_max_A": o3p_max_A,
            "c15_clashes_per_sample": c15_per_s,
            "c15_clashes_total": int(sum(c15_per_s)),
            "c20_clashes_per_sample": c20_per_s,
            "c20_clashes_total": int(sum(c20_per_s)),
        }


# =============================================================================
# 4. RUNTIME PROTENIX SAMPLER HOOK (`PhysicsSteeredDenoiseWrapper`)
# =============================================================================
@torch.no_grad()
def project_o3p_bonds(
    x: torch.Tensor,
    o3p_pairs: torch.Tensor,
    *,
    d_lo: float = 1.52,
    d_hi: float = 1.69,
    n_iters: int = 3,
) -> torch.Tensor:
    """Symmetric SHAKE/RATTLE flat-bottom covalent projection keeping every RNA O3'-P bond in `[d_lo, d_hi]`."""
    if o3p_pairs.numel() == 0:
        return x
    x_out = x.clone()
    idx_i = o3p_pairs[:, 0]
    idx_j = o3p_pairs[:, 1]
    for _ in range(max(1, int(n_iters))):
        pi = x_out[:, idx_i, :]
        pj = x_out[:, idx_j, :]
        diff = pj - pi
        dist = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)  # [B, M, 1]
        target = torch.clamp(dist, min=float(d_lo), max=float(d_hi))
        excess = dist - target  # >0 if stretched, <0 if compressed, 0 if valid
        if float(excess.abs().max().item()) < 1e-6:
            break
        u = diff / torch.clamp(dist, min=1e-8)
        corr = 0.5 * excess * u  # symmetric midpoint restoration (pulls O3' along with P!)
        # Note: every O3' and P belongs to at most one consecutive O3'-P bond (strictly disjoint pairs!)
        x_out[:, idx_i, :] = pi + corr
        x_out[:, idx_j, :] = pj - corr
    return x_out


def compute_normalized_physics_step(
    x: torch.Tensor,
    energy_fn: RNPDiffusionPhysicsEnergy,
    *,
    env: float = 1.0,
    step_lr: float = 0.25,
    max_step_A: float = 0.35,
    rms_floor: float = 2.0,
    project_o3p: bool = True,
    backtrack_max: int = 4,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute one active-atom RMS-normalized, strictly capped & descent-guarded step `dx` w.r.t. `x [B, A, 3]`.

    Guarantees:
      - Zero NaN/Inf (falls back to zero step if any non-finite gradient occurs)
      - Active-atom RMS gradient normalization (size-invariant across 200-2000 aa complexes!)
      - Strict per-atom L2 displacement cap `||dx[b, a]||_2 <= max_step_A`
      - Optional SHAKE covalent O3'-P flat-bottom projection (`[1.52, 1.69] A` -> 0 breaks `<= 1.75 A`)
      - Per-sample backtracking descent guard eliminating stiff-spring / clash oscillation!
    """
    if env <= 0.0 or step_lr <= 0.0 or max_step_A <= 0.0:
        with torch.no_grad():
            tot, raw = energy_fn.evaluate_terms(x)
        return torch.zeros_like(x), {
            "total": float(tot.mean().item()),
            "terms": {k: float(v.mean().item()) for k, v in raw.items()},
            "grad_rms": 0.0,
            "grad_max": 0.0,
            "step_rms_A": 0.0,
            "step_max_A": 0.0,
            "nonfinite_fallback": False,
        }

    with torch.enable_grad():
        x_var = x.detach().clone().requires_grad_(True)
        total_e, raw_terms = energy_fn.evaluate_terms(x_var)
        (grad,) = torch.autograd.grad(total_e.sum(), x_var, create_graph=False)

    grad_det = grad.detach()
    e_init = total_e.detach()
    if (not torch.isfinite(grad_det).all()) or (not torch.isfinite(e_init).all()):
        return torch.zeros_like(x), {
            "total": float(e_init.mean().item()) if torch.isfinite(e_init).all() else 0.0,
            "terms": {
                k: (float(v.detach().mean().item()) if torch.isfinite(v).all() else 0.0)
                for k, v in raw_terms.items()
            },
            "grad_rms": 0.0,
            "grad_max": 0.0,
            "step_rms_A": 0.0,
            "step_max_A": 0.0,
            "nonfinite_fallback": True,
        }

    # Active-atom RMS gradient norm per sample [B, 1] (prevents zero-grad atom dilution!)
    g_norms = torch.linalg.vector_norm(grad_det, dim=-1)  # [B, A]
    active_mask = (g_norms > 1e-6).to(dtype=grad_det.dtype)
    n_active = torch.clamp(active_mask.sum(dim=-1, keepdim=True), min=1.0)
    g_rms = torch.sqrt((g_norms * g_norms * active_mask).sum(dim=-1, keepdim=True) / n_active + 1e-12)
    denom = torch.sqrt(g_rms * g_rms + float(rms_floor) * float(rms_floor))

    base_step = -(float(step_lr) * float(env)) * (grad_det / denom.unsqueeze(-1))
    o3p_pairs = energy_fn._tensors(x.device, x.dtype)["o3p_pairs"]

    def _finalize_dx(step_proposal: torch.Tensor) -> torch.Tensor:
        a_norm = torch.linalg.vector_norm(step_proposal, dim=-1, keepdim=True)
        dx_c = step_proposal * torch.clamp(float(max_step_A) / torch.clamp(a_norm, min=1e-12), max=1.0)
        if project_o3p and o3p_pairs.numel() > 0:
            x_proj = project_o3p_bonds(
                x + dx_c, o3p_pairs, d_lo=energy_fn.o3p_lo_A, d_hi=energy_fn.o3p_hi_A, n_iters=3
            )
            dx_c = x_proj - x
            # Re-verify strict per-atom cap <= max_step_A
            a_norm2 = torch.linalg.vector_norm(dx_c, dim=-1, keepdim=True)
            dx_c = dx_c * torch.clamp(float(max_step_A) / torch.clamp(a_norm2, min=1e-12), max=1.0)
        return dx_c

    B = x.shape[0]
    alpha = torch.ones((B, 1, 1), device=x.device, dtype=x.dtype)
    dx = _finalize_dx(base_step)

    # Per-sample Armijo/monotonicity backtracking (0 extra autograd passes; prevents stiff-spring overshoot!)
    if backtrack_max > 0:
        with torch.no_grad():
            for _ in range(int(backtrack_max)):
                e_trial, _ = energy_fn.evaluate_terms(x + dx)
                bad = (~torch.isfinite(e_trial)) | (e_trial > e_init + 1e-6)
                if not bad.any():
                    break
                alpha = torch.where(bad.view(B, 1, 1), 0.5 * alpha, alpha)
                dx_new = _finalize_dx(alpha * base_step)
                dx = torch.where(bad.view(B, 1, 1), dx_new, dx)
            # Final safeguard: if any sample still increased energy, zero only that sample's step
            e_final, _ = energy_fn.evaluate_terms(x + dx)
            still_bad = (~torch.isfinite(e_final)) | (e_final > e_init + 1e-6)
            if still_bad.any():
                dx = torch.where(still_bad.view(B, 1, 1), torch.zeros_like(dx), dx)

    realized_atom = torch.linalg.vector_norm(dx, dim=-1)
    step_rms = float(torch.sqrt(torch.mean(realized_atom * realized_atom)).item())
    step_max = float(realized_atom.max().item())

    return dx, {
        "total": float(e_init.mean().item()),
        "terms": {k: float(v.detach().mean().item()) for k, v in raw_terms.items()},
        "grad_rms": float(g_rms.mean().item()),
        "grad_max": float(g_norms.max().item()),
        "step_rms_A": step_rms,
        "step_max_A": step_max,
        "nonfinite_fallback": False,
    }


def active_terms_for_arm(arm: str, *, c2_active: bool = False) -> Tuple[str, ...]:
    """Return canonical active physics/restraint term names for a given steering arm."""
    if arm == "baseline":
        return ()
    base = ["elec", "pi", "hb", "clash", "o3p_guard"]
    if c2_active:
        base.append("c2_sym")
    if arm == "S0_blind_phys":
        return tuple(base)
    if arm == "S1_phys_rfm2d":
        return tuple(base + ["rfm_bp"])
    if arm in ("S2_phys_rfm_1xl_ns", "S3_phys_rfm_2xl_ns"):
        return tuple(base + ["rfm_bp", "loose_xl", "noisy_saxs"])
    raise ValueError(f"Unknown arm: {arm}")


class PhysicsSteeredDenoiseWrapper:
    """Zero-mutation runtime wrapper around `Protenix.diffusion_module` for `sample_diffusion(denoise_net=...)`.

    Signature-verified against `Protenix/protenix/model/generator.py:sample_diffusion` (L234-L248) and
    `Protenix/protenix/model/modules/diffusion.py:DiffusionModule.forward` (L496-L600).
    When `arm == "baseline"`, passes `x0_raw` through with ZERO modifications (bitwise identical to Raw Protenix-v2).
    """

    def __init__(
        self,
        base_denoise_net: Callable[..., torch.Tensor],
        energy_fn: Optional[RNPDiffusionPhysicsEnergy],
        *,
        arm: str = "S0_blind_phys",
        n_step: int = 200,
        t_start_frac: float = 0.50,
        t_end_frac: float = 0.95,
        step_lr: float = 0.25,
        max_step_A: float = 0.35,
        rms_floor: float = 2.0,
        n_inner_steps: int = 1,
        ramp_frac: float = 0.10,
    ) -> None:
        self._base = base_denoise_net
        self._energy = energy_fn
        self.arm = str(arm)
        self.n_step = int(n_step)
        self.start_step = int(round(float(t_start_frac) * self.n_step))
        self.end_step = int(round(float(t_end_frac) * self.n_step))
        self.step_lr = float(step_lr)
        self.max_step_A = float(max_step_A)
        self.rms_floor = float(rms_floor)
        self.n_inner_steps = max(1, int(n_inner_steps))
        self.ramp_frac = float(ramp_frac)

        self._step_idx: int = 0
        self.grad_norms: List[Dict[str, Any]] = []
        self.energy_trace: List[Dict[str, Any]] = []

    def reset_telemetry(self) -> None:
        self._step_idx = 0
        self.grad_norms.clear()
        self.energy_trace.clear()

    def __call__(
        self,
        x_noisy: torch.Tensor,
        t_hat_noise_level: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: Optional[torch.Tensor],
        pair_z: Optional[torch.Tensor],
        p_lm: Optional[torch.Tensor],
        c_l: Optional[torch.Tensor],
        chunk_size: Optional[int] = None,
        inplace_safe: bool = False,
        enable_efficient_fusion: bool = False,
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        step_i = self._step_idx
        self._step_idx += 1
        t_hat_val = float(t_hat_noise_level.reshape(-1)[0].item())

        x0_raw = self._base(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat_noise_level,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            chunk_size=chunk_size,
            inplace_safe=inplace_safe,
            enable_efficient_fusion=enable_efficient_fusion,
            **extra_kwargs,
        )

        # Baseline or outside steering window -> return unmodified x0_raw (0.0 diff!)
        if self.arm == "baseline" or self._energy is None:
            self.grad_norms.append({
                "step": step_i, "t_hat": round(t_hat_val, 5), "active": False, "env": 0.0,
                "grad_rms": 0.0, "grad_max": 0.0, "step_rms_A": 0.0, "step_max_A": 0.0,
            })
            return x0_raw

        env = cosine_window_envelope(step_i, self.start_step, self.end_step, ramp_frac=self.ramp_frac)
        if env <= 0.0:
            self.grad_norms.append({
                "step": step_i, "t_hat": round(t_hat_val, 5), "active": False, "env": 0.0,
                "grad_rms": 0.0, "grad_max": 0.0, "step_rms_A": 0.0, "step_max_A": 0.0,
            })
            return x0_raw

        orig_shape = x0_raw.shape
        n_atoms = orig_shape[-2]
        x_cur = x0_raw.detach().reshape(-1, n_atoms, 3)
        x_start = x_cur.clone()
        last_info: Dict[str, Any] = {}
        inner_lr = self.step_lr / float(self.n_inner_steps)
        for _ in range(self.n_inner_steps):
            dx_sub, last_info = compute_normalized_physics_step(
                x_cur,
                self._energy,
                env=env,
                step_lr=inner_lr,
                max_step_A=self.max_step_A,
                rms_floor=self.rms_floor,
            )
            x_cur = x_cur + dx_sub

        # Enforce cumulative per-diffusion-step per-atom cap <= max_step_A
        tot_dx = x_cur - x_start
        tot_norm = torch.linalg.vector_norm(tot_dx, dim=-1, keepdim=True)
        tot_dx = tot_dx * torch.clamp(self.max_step_A / torch.clamp(tot_norm, min=1e-12), max=1.0)
        x_steered = (x_start + tot_dx).reshape(orig_shape).to(dtype=x0_raw.dtype)

        realized = torch.linalg.vector_norm(tot_dx, dim=-1)
        step_rms = float(torch.sqrt(torch.mean(realized * realized)).item())
        step_max = float(realized.max().item())

        self.grad_norms.append({
            "step": step_i,
            "t_hat": round(t_hat_val, 5),
            "active": True,
            "env": round(env, 4),
            "grad_rms": round(last_info.get("grad_rms", 0.0), 5),
            "grad_max": round(last_info.get("grad_max", 0.0), 5),
            "step_rms_A": round(step_rms, 5),
            "step_max_A": round(step_max, 5),
        })
        e_rec = {"step": step_i, "t_hat": round(t_hat_val, 5), "active": True, "total": round(last_info.get("total", 0.0), 4)}
        for k, v in last_info.get("terms", {}).items():
            e_rec[k] = round(v, 4)
        self.energy_trace.append(e_rec)

        return x_steered


# =============================================================================
# 5. TARGET MANIFEST, EXPERIMENTAL RESTRAINT PROXY & mmCIF WRITER
# =============================================================================
def parse_clean_mmcif(cif_path: Path) -> Dict[str, Any]:
    """Pure-Python mmCIF parser matching Exp 1 / Exp 5 (`label_seq_id` aligned)."""
    lines = cif_path.read_text(encoding="utf-8").splitlines()
    cols: List[str] = []
    in_atom = False
    chains, res_ids, res_names, atom_names, elements, coords, is_p, is_r = [], [], [], [], [], [], [], []
    col_map: Dict[str, int] = {}

    for line in lines:
        s = line.strip()
        if not s:
            if in_atom and col_map:
                in_atom = False
            continue
        if s.startswith("_atom_site."):
            cols.append(s)
            in_atom = True
            continue
        if in_atom and cols and not col_map:
            col_map = {c: i for i, c in enumerate(cols)}
        if in_atom and col_map:
            if s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                if chains:
                    break
                continue
            toks: List[str] = []
            i, n_s = 0, len(s)
            while i < n_s:
                while i < n_s and s[i].isspace():
                    i += 1
                if i >= n_s:
                    break
                if s[i] in ("'", '"'):
                    q = s[i]
                    i += 1
                    j = s.find(q, i)
                    if j == -1:
                        toks.append(s[i:])
                        break
                    toks.append(s[i:j])
                    i = j + 1
                else:
                    j = i
                    while j < n_s and not s[j].isspace():
                        j += 1
                    toks.append(s[i:j])
                    i = j
            if len(toks) < len(cols):
                continue
            if toks[col_map.get("_atom_site.group_PDB", 0)] not in ("ATOM", "HETATM"):
                continue
            el = toks[col_map["_atom_site.type_symbol"]].strip().upper()
            if el == "H":
                continue
            rn = toks[col_map.get("_atom_site.label_comp_id", col_map.get("_atom_site.auth_comp_id", 0))].strip().upper()
            pf = rn in PROT_RES_SET
            rf = rn in RNA_RES_SET
            if not (pf or rf):
                continue
            cid = toks[col_map.get("_atom_site.auth_asym_id", col_map.get("_atom_site.label_asym_id", 0))].strip()
            rseq_str = toks[col_map.get("_atom_site.label_seq_id", col_map.get("_atom_site.auth_seq_id", 0))].strip()
            if rseq_str in (".", "?"):
                rseq_str = toks[col_map["_atom_site.auth_seq_id"]].strip()
            rseq = int(rseq_str)
            an = toks[col_map.get("_atom_site.label_atom_id", col_map.get("_atom_site.auth_atom_id", 0))].strip().upper()
            chains.append(cid)
            res_ids.append(rseq)
            res_names.append(rn)
            atom_names.append(an)
            elements.append(el)
            coords.append([
                float(toks[col_map["_atom_site.Cartn_x"]]),
                float(toks[col_map["_atom_site.Cartn_y"]]),
                float(toks[col_map["_atom_site.Cartn_z"]]),
            ])
            is_p.append(pf)
            is_r.append(rf)
    return {
        "chain": np.array(chains, dtype=object),
        "res_id": np.array(res_ids, dtype=np.int32),
        "res_name": np.array(res_names, dtype=object),
        "atom_name": np.array(atom_names, dtype=object),
        "element": np.array(elements, dtype=object),
        "xyz": np.array(coords, dtype=np.float64),
        "is_prot": np.array(is_p, dtype=bool),
        "is_rna": np.array(is_r, dtype=bool),
    }


def load_cohort_target_spec(cohort: str, tid: str) -> Dict[str, Any]:
    """Resolve entities, protein MSA paths (ZERO RNA MSA!), PDB ID, and native CIF for any C5/C6 target."""
    if cohort == "C6":
        man_path = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        by_role = {x["role"]: Path(x["path"]) for x in man["blind_files_allowlist"]}
        mv = json.loads(by_role["blind_model_view"].read_text(encoding="utf-8"))
        pidx = json.loads(by_role["blind_prot_msa_index"].read_text(encoding="utf-8"))
        mtgt = next(t for t in mv["targets"] if t["opaque_target_id"] == tid)
        prot_msas: Dict[int, Tuple[Path, Path]] = {}
        for e in mtgt["entities"]:
            if e["norm_poly_type"] == "proteinChain":
                lidx = int(e["local_entity_idx"])
                puid = pidx["target_local_entity_to_puid"][f"{tid}|L{lidx}"]
                prot_msas[lidx] = (
                    by_role[f"blind_prot_msa_{puid}_pairing.a3m"],
                    by_role[f"blind_prot_msa_{puid}_non_pairing.a3m"],
                )
        add7 = json.loads(
            (CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out" / "card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text()
        )
        te = add7["per_target_evaluation"][tid]
        pdb = str(te["pdb_id"])
        nat_cif = CARD6_DIR / "live_gate3c_c6_1_refs_v4_root" / f"{pdb}_ba1_clean.cif"
        exp_ifaces = list(te["expected_native_pr_interfaces"])
        # Grab canonical native_to_pred chain mapping from top M0_LREL sample
        slots = [
            s
            for sk in ("u", "v")
            for s in te["arms"]["M0_LREL"]["sets"][sk]["samples"]
            if s.get("native_to_pred_chain_map")
        ]
        nat_to_pred = dict(slots[0]["native_to_pred_chain_map"])
    elif cohort == "C5":
        mv = json.loads((CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_model_view_v4_nobody.json").read_text())
        pdir = CARD5_DIR / "live_gate2_blind_prot_msa_v2_out"
        pidx = json.loads((pdir / "blind_protein_msa_index_v2.json").read_text())
        mtgt = next(t for t in mv["targets"] if t["opaque_target_id"] == tid)
        puid = pidx["opaque_target_to_puid"][tid]
        prec = pidx["unique_proteins"][puid]
        pp = pdir / prec["files"]["pairing.a3m"]["relpath"]
        pu = pdir / prec["files"]["non_pairing.a3m"]["relpath"]
        prot_msas = {
            int(e["local_entity_idx"]): (pp, pu)
            for e in mtgt["entities"]
            if e["norm_poly_type"] == "proteinChain"
        }
        c5_eval = json.loads(
            (CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out" / "gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text()
        )
        te = c5_eval["per_target_evaluation"][tid]
        pdb = str(te["pdb_id"])
        nat_cif = CARD5_DIR / "gate3c_eval_refs_v4_root_only" / f"{pdb}_ba1_clean.cif"
        exp_ifaces = list(te["expected_native_pr_interfaces"])
        slots = [
            s
            for sk in ("u", "v")
            for s in te["arms"]["M0_OFF"]["sets"][sk]["samples"]
            if s.get("native_to_pred_chain_map")
        ]
        nat_to_pred = dict(slots[0]["native_to_pred_chain_map"])
    else:
        raise ValueError(f"Unsupported cohort {cohort!r}; expected 'C5' or 'C6'")

    rfm_npz = RFM_2D_CACHE / f"{cohort}_{tid}_{pdb}_rfm2d.npz"
    return {
        "cohort": cohort,
        "tid": tid,
        "pdb": pdb,
        "entities": list(mtgt["entities"]),
        "total_ba1_len": int(mtgt["total_ba1_len"]),
        "prot_msas": prot_msas,
        "nat_cif": nat_cif,
        "exp_ifaces": exp_ifaces,
        "nat_to_pred": nat_to_pred,
        "rfm_npz": rfm_npz if rfm_npz.is_file() else None,
    }


def extract_loose_xl_pairs(
    meta: Mapping[str, np.ndarray],
    nat: Mapping[str, Any],
    nat_to_pred: Mapping[str, str],
    exp_ifaces: Sequence[str],
    n_xl_per_iface: int,
) -> List[Tuple[int, int]]:
    """Extract `n_xl_per_iface` well-separated (>=12 A) loose crosslink `(prot_CA_idx, rna_C1'_idx)` pairs."""
    if n_xl_per_iface <= 0:
        return []

    # Minimal exact NW sequence-based residue alignment (matching Exp 1)
    def _res1(rn: str) -> str:
        return AA3TO1[rn] if rn in AA3TO1 else (rn[-1] if rn else "X")

    def _chain_seq(arr: Mapping[str, Any], cid: str) -> List[Tuple[int, str]]:
        seen: Dict[int, str] = {}
        order: List[Tuple[int, str]] = []
        for i in np.where(arr["chain"] == cid)[0]:
            rid = int(arr["res_id"][i])
            if rid not in seen:
                ch = _res1(str(arr["res_name"][i]))
                seen[rid] = ch
                order.append((rid, ch))
        return order

    def _nw(nat_res: List[Tuple[int, str]], pred_res: List[Tuple[int, str]]) -> Dict[int, int]:
        pd = dict(pred_res)
        if all((rid in pd and pd[rid] == ch) for rid, ch in nat_res):
            return {rid: rid for rid, _ in nat_res}
        s1 = "".join(c for _, c in nat_res)
        s2 = "".join(c for _, c in pred_res)
        # Exact contiguous substring match first (critical for short resolved crystal fragments like 9VVA 3-nt AGC)
        if 0 < len(s1) <= len(s2):
            hits = []
            start = 0
            while True:
                pos = s2.find(s1, start)
                if pos < 0:
                    break
                hits.append(pos)
                start = pos + 1
            if hits:
                best_pos = min(hits, key=lambda p: abs(pred_res[p][0] - nat_res[0][0]))
                return {nat_res[k][0]: pred_res[best_pos + k][0] for k in range(len(nat_res))}
        m, n = len(s1), len(s2)
        dp = np.zeros((m + 1, n + 1), dtype=np.int32)
        bt = np.zeros((m + 1, n + 1), dtype=np.int8)
        dp[:, 0] = -2 * np.arange(m + 1, dtype=np.int32)
        dp[0, :] = -2 * np.arange(n + 1, dtype=np.int32)
        bt[1:, 0] = 1
        bt[0, 1:] = 2
        for i in range(1, m + 1):
            c1 = s1[i - 1]
            for j in range(1, n + 1):
                sc = dp[i - 1, j - 1] + (2 if c1 == s2[j - 1] else -1)
                up = dp[i - 1, j] - 2
                lf = dp[i, j - 1] - 2
                if sc >= up and sc >= lf:
                    dp[i, j] = sc
                    bt[i, j] = 0
                elif up >= lf:
                    dp[i, j] = up
                    bt[i, j] = 1
                else:
                    dp[i, j] = lf
                    bt[i, j] = 2
        mp: Dict[int, int] = {}
        i, j = m, n
        while i > 0 and j > 0:
            b = int(bt[i, j])
            if b == 0:
                if s1[i - 1] == s2[j - 1]:
                    mp[nat_res[i - 1][0]] = pred_res[j - 1][0]
                i -= 1
                j -= 1
            elif b == 1:
                i -= 1
            else:
                j -= 1
        return mp

    res_maps = {nc: _nw(_chain_seq(nat, nc), _chain_seq(meta, pc)) for nc, pc in nat_to_pred.items()}
    nat_is_rna_ch = {
        str(c): bool(nat["is_rna"][nat["chain"] == c].any())
        for c in set(nat["chain"].tolist())
    }

    all_anchors: List[Tuple[int, int]] = []
    for iface in exp_ifaces:
        nc1, nc2 = iface[0], iface[1]
        if nc1 not in nat_to_pred or nc2 not in nat_to_pred:
            continue
        if nat_is_rna_ch.get(nc1, False) and not nat_is_rna_ch.get(nc2, False):
            nc_p, nc_r = nc2, nc1
        else:
            nc_p, nc_r = nc1, nc2
        pc_p, pc_r = nat_to_pred[nc_p], nat_to_pred[nc_r]
        rm_p, rm_r = res_maps.get(nc_p, {}), res_maps.get(nc_r, {})

        p_lut = {
            int(meta["res_id"][i]): i
            for i in range(len(meta["chain"]))
            if str(meta["chain"][i]) == pc_p and str(meta["atom_name"][i]) == "CA"
        }
        r_lut = {
            int(meta["res_id"][i]): i
            for i in range(len(meta["chain"]))
            if str(meta["chain"][i]) == pc_r and str(meta["atom_name"][i]) == "C1'"
        }
        np_xyz, np_g, nr_xyz, nr_g = [], [], [], []
        for i in range(len(nat["xyz"])):
            c = str(nat["chain"][i])
            r = int(nat["res_id"][i])
            a = str(nat["atom_name"][i])
            if c == nc_p and a == "CA" and r in rm_p and rm_p[r] in p_lut:
                np_xyz.append(nat["xyz"][i])
                np_g.append(p_lut[rm_p[r]])
            elif c == nc_r and a == "C1'" and r in rm_r and rm_r[r] in r_lut:
                nr_xyz.append(nat["xyz"][i])
                nr_g.append(r_lut[rm_r[r]])
        if not np_xyz or not nr_xyz:
            continue
        P = np.asarray(np_xyz, dtype=np.float64)
        R = np.asarray(nr_xyz, dtype=np.float64)
        D = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1))
        cands = []
        for i in range(len(np_g)):
            j = int(np.argmin(D[i]))
            if D[i, j] < 11.5:
                cands.append((float(D[i, j]), int(np_g[i]), int(nr_g[j]), P[i]))
        cands.sort(key=lambda x: x[0])
        if not cands:
            continue
        chosen = [cands[0]]
        while len(chosen) < n_xl_per_iface and len(chosen) < len(cands):
            chosen_ids = {(x[1], x[2]) for x in chosen}
            rem = [x for x in cands if (x[1], x[2]) not in chosen_ids]
            if not rem:
                break
            far = [x for x in rem if min(float(np.linalg.norm(x[3] - c[3])) for c in chosen) >= 12.0]
            if not far:
                far = [x for x in rem if min(float(np.linalg.norm(x[3] - c[3])) for c in chosen) >= 10.0]
            if far:
                far.sort(key=lambda x: x[0])
                chosen.append(far[0])
            else:
                # Fallback: pick candidate maximizing minimum distance to already chosen anchors
                rem.sort(key=lambda x: -min(float(np.linalg.norm(x[3] - c[3])) for c in chosen))
                chosen.append(rem[0])
        for _, pi_g, ri_g, _ in chosen[:n_xl_per_iface]:
            all_anchors.append((pi_g, ri_g))

    return all_anchors


def write_minimal_mmcif(path: Path, meta: Mapping[str, np.ndarray], xyz: np.ndarray, entry_id: str) -> None:
    """Write standard all-atom mmCIF compatible with Official DockQ 2.1.3."""
    lines = [
        f"data_{entry_id}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    chains = meta["chain"]
    rids = meta["res_id"]
    rns = meta["res_name"]
    ans = meta["atom_name"]
    els = meta["element"]
    ch_to_ent: Dict[str, int] = {}
    for c in chains:
        sc = str(c)
        if sc not in ch_to_ent:
            ch_to_ent[sc] = len(ch_to_ent) + 1
    for i in range(len(xyz)):
        ch = str(chains[i])
        rid = int(rids[i])
        rn = str(rns[i])
        an = str(ans[i])
        el = str(els[i]) if str(els[i]) else an[0]
        an_q = f'"{an}"' if "'" in an else an
        x, y, z = float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])
        lines.append(
            f"ATOM {i+1} {el} {an_q} . {rn} {ch} {ch_to_ent[ch]} {rid} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 50.00 {rid} {rn} {ch} {an_q} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 6. PROTENIX-V2 H800 DETERMINISTIC FP32 INFERENCE ENGINE (LAZY IMPORTS!)
# =============================================================================
def _lock_fp32_deterministic() -> None:
    os.environ["LAYERNORM_TYPE"] = "torch"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["PROTENIX_ROOT_DIR"] = str(PROTENIX_CCD_ROOT)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def _deep_update(d: Dict[str, Any], u: Mapping[str, Any]) -> Dict[str, Any]:
    for k, v in u.items():
        if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
            _deep_update(d[k], v)
        else:
            d[k] = copy.deepcopy(v)
    return d


@contextlib.contextmanager
def _chunked_fp32_transition_ctx():
    """Bit-exact FP32 inference chunking for Protenix `Transition.forward` (zero edits to /Protenix/)."""
    from protenix.model.modules.primitives import Transition

    orig_fwd = Transition.forward

    def _chunked_fwd(self: Any, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return orig_fwd(self, x)
        other_dims = x.shape[:-1]
        dim_size = x.shape[-1]
        size = x.shape[-2]
        x_flat = x.reshape(-1, dim_size)
        n_rows = int(x_flat.shape[0])
        chunk_num = 16 if n_rows > 2_000_000 else (8 if (size >= 3200 or n_rows > 1_000_000) else 1)
        if chunk_num == 1:
            return orig_fwd(self, x)
        chunks = torch.chunk(x_flat, chunk_num, dim=-2)
        outputs = torch.empty((n_rows, self.c_in), dtype=x_flat.dtype, device=x_flat.device)
        start = 0
        for chunk in chunks:
            y = self.layernorm1(chunk)
            a = F.silu(self.linear_no_bias_a(y), True)
            b = self.linear_no_bias_b(y)
            del y
            b *= a
            del a
            b = self.linear_no_bias(b)
            outputs[start : start + b.shape[0]] = b
            start += b.shape[0]
            del b
        return outputs.reshape(*other_dims, self.c_in)

    Transition.forward = _chunked_fwd  # type: ignore[assignment]
    try:
        yield
    finally:
        Transition.forward = orig_fwd  # type: ignore[assignment]


@contextlib.contextmanager
def _deterministic_msa_subsample_ctx(cyc: int, seed: int = LOCKED_TRUNK_SEED):
    """Exact Card #5 / Card #6 deterministic MSA row subsampling (no RNA MSA!)."""
    from protenix.model.modules import pairformer as ptx_pairformer

    orig_fn = ptx_pairformer.sample_msa_feature_dict_random_without_replacement

    def _wrapped(
        feat_dict: Dict[str, torch.Tensor],
        dim_dict: Dict[str, int],
        cutoff: int = LOCKED_EXPECTED_MSA_CUTOFF,
        lower_bound: int = 1,
        strategy: str = "random",
    ) -> Dict[str, torch.Tensor]:
        msa_len = int(feat_dict["msa"].size(dim_dict["msa"]))
        if msa_len <= cutoff:
            idx = torch.arange(msa_len, device=feat_dict["msa"].device, dtype=torch.long)
        else:
            g = torch.Generator(device="cpu").manual_seed(seed + cyc * 1009)
            perm = torch.randperm(msa_len - lower_bound, generator=g)[: cutoff - lower_bound] + lower_bound
            idx = torch.cat([torch.arange(lower_bound, dtype=torch.long), perm], dim=0).to(feat_dict["msa"].device)
        return {k: (torch.index_select(v, dim=dim_dict[k], index=idx) if k in dim_dict else v) for k, v in feat_dict.items()}

    ptx_pairformer.sample_msa_feature_dict_random_without_replacement = _wrapped
    try:
        yield
    finally:
        ptx_pairformer.sample_msa_feature_dict_random_without_replacement = orig_fn


def build_protenix_m0_features(target_spec: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], Dict[str, np.ndarray]]:
    """Build exact Raw Protenix-v2 `M0` (`use_rna_msa = False`) 33-key features & normalized atom metadata."""
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    from protenix.data.utils import data_type_transform, make_dummy_feature
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import dict_to_tensor

    seed_everything(42, deterministic=True)
    ptx_seqs: List[Dict[str, Any]] = []
    for e in sorted(target_spec["entities"], key=lambda x: int(x["local_entity_idx"])):
        lidx = int(e["local_entity_idx"])
        if e["norm_poly_type"] == "proteinChain":
            p_pair, p_unp = target_spec["prot_msas"][lidx]
            ptx_seqs.append({
                "proteinChain": {
                    "sequence": e["canonical_seq"],
                    "count": int(e["ba1_copies"]),
                    "pairedMsaPath": str(p_pair),
                    "unpairedMsaPath": str(p_unp),
                }
            })
        elif e["norm_poly_type"] == "rnaSequence":
            # STRICTLY ZERO RNA MSA (`use_rna_msa = False`)!
            ptx_seqs.append({
                "rnaSequence": {
                    "sequence": e["canonical_seq"],
                    "count": int(e["ba1_copies"]),
                }
            })
        else:
            raise RuntimeError(f"Unsupported entity type: {e['norm_poly_type']}")

    sample_dict = {"name": f"{target_spec['cohort'].lower()}_{target_spec['tid'].lower()}_m0", "sequences": ptx_seqs}
    s2f = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
    feat_dict, atom_array, _ = s2f.get_feature_dict()
    feat_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()

    msa_raw = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sample_dict["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=False,
    )
    feat_dict.update(dict_to_tensor(msa_raw))
    feat_dict = make_dummy_feature(features_dict=feat_dict, dummy_feats=["template"])
    feat_full = data_type_transform(feat_or_label_dict=feat_dict)
    me0 = {k: feat_full[k] for k in MODEL_ENTRY_ALL_KEYS}

    atom_meta = normalize_atom_meta({
        "chain": [str(c).strip() for c in atom_array.chain_id],
        "res_id": [int(r) for r in atom_array.res_id],
        "res_name": [str(r).strip().upper() for r in atom_array.res_name],
        "atom_name": [str(a).strip().upper() for a in atom_array.atom_name],
        "element": [str(el).strip().upper() for el in atom_array.element],
        "is_prot": me0["is_protein"].cpu().numpy().astype(bool),
        "is_rna": me0["is_rna"].cpu().numpy().astype(bool),
    })
    return me0, atom_meta


def load_raw_protenix_v2(device: torch.device, *, n_sample: int = 5) -> Tuple[Any, Any]:
    """Load unmodified `Raw protenix-v2.pt` in deterministic FP32 (`use_rna_msa = False`, `TF32 = False`)."""
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))
    from configs.configs_base import configs as base_cfg
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs
    from protenix.model.protenix import Protenix

    cfg_dict = _deep_update(
        copy.deepcopy({**base_cfg, "data": data_configs, **inference_configs}),
        model_configs["protenix-v2"],
    )
    cfg = parse_configs(configs=cfg_dict, arg_str="", fill_required_with_null=True)
    cfg.model.N_cycle = 10
    cfg.sample_diffusion.N_sample = int(n_sample)
    cfg.use_template = False
    cfg.use_rna_msa = False
    cfg.use_msa = True
    cfg.msa_pair_as_unpair = True
    cfg.dtype = "fp32"

    def _blank(w: torch.Tensor, *a: Any, **kw: Any) -> None:
        with torch.no_grad():
            w.fill_(float("nan"))

    with patch("protenix.model.triangular.layers.trunc_normal_init_", _blank), patch(
        "protenix.model.modules.primitives.trunc_normal_init_", _blank
    ):
        v2 = Protenix(cfg)

    _lock_fp32_deterministic()
    sd = {
        k.removeprefix("module."): x
        for k, x in torch.load(PROTENIX_CKPT, weights_only=True, map_location="cpu", mmap=True)["model"].items()
    }
    v2.load_state_dict(sd, strict=True)
    v2.float().to(device).eval().requires_grad_(False)
    del sd
    return v2, cfg


@torch.no_grad()
def run_protenix_steering(args: argparse.Namespace) -> Dict[str, Any]:
    """End-to-end H800 Raw Protenix-v2 diffusion-time physics steering pipeline."""
    t_total0 = time.perf_counter()
    _lock_fp32_deterministic()
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))
    from protenix.model import generator as ptx_gen
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    spec = load_cohort_target_spec(args.cohort, args.tid)
    pdb = spec["pdb"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.cohort}_{args.tid}_{pdb}_{args.arm}_s{args.seed}"

    t_load0 = time.perf_counter()
    me0_cpu, atom_meta = build_protenix_m0_features(spec)

    # Resolve optional RFM 2D & realistic sparse experimental restraints strictly per arm
    use_rfm = args.arm in ("S1_phys_rfm2d", "S2_phys_rfm_1xl_ns", "S3_phys_rfm_2xl_ns")
    use_saxs = args.arm in ("S2_phys_rfm_1xl_ns", "S3_phys_rfm_2xl_ns")
    n_xl = 1 if args.arm == "S2_phys_rfm_1xl_ns" else (2 if args.arm == "S3_phys_rfm_2xl_ns" else 0)

    rfm_npz = spec["rfm_npz"] if use_rfm else None
    xl_pairs: List[Tuple[int, int]] = []
    obs_saxs_noisy: Optional[np.ndarray] = None
    nat_parsed: Optional[Dict[str, Any]] = None

    if use_saxs or n_xl > 0 or args.eval_dockq:
        if spec["nat_cif"].is_file():
            nat_parsed = parse_clean_mmcif(spec["nat_cif"])
    if use_saxs and nat_parsed is not None:
        nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
        nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
        obs_saxs_noisy = synthesize_realistic_noisy_saxs(
            nat_p_ca, nat_r_b, seed_key=f"{args.cohort}_{args.tid}", noise_std=0.03, scale_a=1.12, offset_b=0.003
        )
    if n_xl > 0 and nat_parsed is not None:
        xl_pairs = extract_loose_xl_pairs(
            atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=n_xl
        )

    c2_flag = False
    if args.c2_sym == "on":
        c2_flag = True
    elif args.c2_sym == "auto":
        c2_flag = detect_c2_homodimer_chains(atom_meta) is not None

    ctx = build_steering_context(
        atom_meta,
        rfm_npz_path=rfm_npz,
        rfm_p_min=args.rfm_p_min,
        xl_pairs=xl_pairs,
        xl_bound_A=args.xl_bound,
        obs_saxs_I_noisy=obs_saxs_noisy,
        enable_c2_sym=c2_flag,
    )
    weights = SteeringWeights(
        elec=args.w_elec,
        pi=args.w_pi,
        hb=args.w_hb,
        clash=args.w_clash,
        o3p_guard=args.w_o3p,
        rfm_bp=args.w_rfm,
        loose_xl=args.w_xl,
        noisy_saxs=args.w_saxs,
        c2_sym=args.w_c2,
    )
    act_terms = active_terms_for_arm(args.arm, c2_active=bool(ctx.meta["c2_sym_active"]))
    energy_fn = RNPDiffusionPhysicsEnergy(ctx, weights, active_terms=act_terms) if act_terms else None

    v2, cfg = load_raw_protenix_v2(device, n_sample=args.n_sample)
    load_s = round(time.perf_counter() - t_load0, 3)

    # 1. Deterministic FP32 Pairformer Trunk (ZERO RNA MSA!)
    t_trunk0 = time.perf_counter()
    seed_everything(LOCKED_TRUNK_SEED, deterministic=True)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(LOCKED_TRUNK_SEED)

    f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
    n_tok = int(len(f["token_index"]))
    chunk_size = 32 if n_tok > 1500 else (128 if n_tok > 700 else None)

    trunk_cache_path = out_dir / "trunk_cache" / f"{args.cohort}_{args.tid}_{pdb}_m0_trunk.pt"
    if args.cache_trunk and trunk_cache_path.is_file():
        tc = torch.load(trunk_cache_path, weights_only=True, map_location=device)
        s_inputs, ss, zz = tc["s_inputs"], tc["ss"], tc["zz"]
    else:
        with _chunked_fp32_transition_ctx():
            s_inputs = v2.input_embedder(f, inplace_safe=False, chunk_size=chunk_size)
            s_init = v2.linear_no_bias_sinit(s_inputs)
            z_init = v2.linear_no_bias_zinit1(s_init)[..., None, :] + v2.linear_no_bias_zinit2(s_init)[..., None, :, :]
            z_init = z_init + v2.relative_position_encoding(f["relp"])
            z_init = z_init + v2.linear_no_bias_token_bond(f["token_bonds"].unsqueeze(dim=-1))

            ss = torch.zeros_like(s_init)
            zz = torch.zeros_like(z_init)
            for cyc in range(10):
                z_pre = z_init + v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(zz))
                if v2.template_embedder.n_blocks > 0:
                    z_pre = z_pre + v2.template_embedder(
                        f, z_pre, triangle_multiplicative="torch", triangle_attention="torch",
                        inplace_safe=False, chunk_size=chunk_size,
                    )
                with _deterministic_msa_subsample_ctx(cyc, seed=LOCKED_TRUNK_SEED):
                    z_post = v2.msa_module(
                        f, z_pre, s_inputs, pair_mask=None,
                        triangle_multiplicative="torch", triangle_attention="torch",
                        inplace_safe=False, chunk_size=chunk_size,
                    )
                del z_pre
                s_cur = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss))
                z_cur = z_post
                del z_post
                for blk in v2.pairformer_stack.blocks:
                    s_cur, z_cur = blk(
                        s_cur, z_cur, pair_mask=None,
                        triangle_multiplicative="torch", triangle_attention="torch",
                        inplace_safe=False, chunk_size=chunk_size,
                    )
                ss, zz = s_cur, z_cur
                del s_cur, z_cur
            del z_init, s_init
        if args.cache_trunk:
            trunk_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"s_inputs": s_inputs.cpu(), "ss": ss.cpu(), "zz": zz.cpu()}, trunk_cache_path)

    if device.type == "cuda":
        torch.cuda.synchronize()
    trunk_s = round(time.perf_counter() - t_trunk0, 3)

    # 2. Steered 200-Step Reverse Diffusion Sampling
    logits = v2.distogram_head(zz)
    diff = v2.diffusion_module
    pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)
    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    p_lm, c_l = diff.atom_attention_encoder.prepare_cache(**{a: f[a] for a in req}, r_l=True, z=pc, inplace_safe=False)
    noise_sched = v2.inference_noise_scheduler(N_step=args.n_step, device=device, dtype=torch.float32)
    contact_probs = sample_confidence.compute_contact_prob(
        distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
    )

    seed_everything(args.seed, deterministic=True)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    wrapper = PhysicsSteeredDenoiseWrapper(
        base_denoise_net=diff,
        energy_fn=energy_fn,
        arm=args.arm,
        n_step=args.n_step,
        t_start_frac=args.t_start_frac,
        t_end_frac=args.t_end_frac,
        step_lr=args.step_lr,
        max_step_A=args.max_step_A,
        n_inner_steps=args.n_inner_steps,
    )

    t_diff0 = time.perf_counter()
    x_pred = ptx_gen.sample_diffusion(
        denoise_net=wrapper,
        input_feature_dict=f,
        s_inputs=s_inputs,
        s_trunk=ss,
        z_trunk=None,
        pair_z=pc,
        p_lm=p_lm,
        c_l=c_l,
        noise_schedule=noise_sched,
        N_sample=args.n_sample,
        gamma0=0.8,
        gamma_min=1.0,
        noise_scale_lambda=1.003,
        step_scale_eta=1.5,
        diffusion_chunk_size=None,
        inplace_safe=False,
        attn_chunk_size=None,
        enable_efficient_fusion=False,
        guidance_configs=None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    diff_s = round(time.perf_counter() - t_diff0, 3)

    # 3. Protenix Confidence Head
    t_conf0 = time.perf_counter()
    with _chunked_fp32_transition_ctx():
        plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
            input_feature_dict=f,
            s_inputs=s_inputs,
            s_trunk=ss,
            z_trunk=zz,
            pair_mask=None,
            x_pred_coords=x_pred,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            inplace_safe=False,
            chunk_size=chunk_size,
        )
    sc_list, _ = sample_confidence.compute_full_data_and_summary(
        configs=cfg,
        pae_logits=pae_l,
        plddt_logits=plddt_l,
        pde_logits=pde_l,
        contact_probs=contact_probs,
        token_asym_id=f["asym_id"],
        token_has_frame=f["has_frame"],
        atom_coordinate=x_pred,
        atom_to_token_idx=f["atom_to_token_idx"],
        atom_is_polymer=1 - f["is_ligand"],
        N_recycle=10,
        interested_atom_mask=None,
        return_full_data=False,
        mol_id=None,
        elements_one_hot=None,
    )
    conf_list = [
        {k: (float(sc[k]) if math.isfinite(float(sc[k])) else None) for k in ("ranking_score", "has_clash", "ptm", "plddt", "iptm") if k in sc}
        for sc in sc_list
    ]
    if device.type == "cuda":
        torch.cuda.synchronize()
    conf_s = round(time.perf_counter() - t_conf0, 3)

    # 4. Geometry & Final Energy Audit
    audit_e = RNPDiffusionPhysicsEnergy(ctx, weights, active_terms=RNPDiffusionPhysicsEnergy.ALL_TERMS)
    geom_audit = audit_e.audit_geometry(x_pred)
    final_tot_e, final_raw_e = audit_e.evaluate_terms(x_pred)
    final_e_per_sample = [
        {
            "sample": s_i,
            "total": round(float(final_tot_e[s_i].item()), 4),
            **{k: round(float(v[s_i].item()), 4) for k, v in final_raw_e.items()},
        }
        for s_i in range(args.n_sample)
    ]

    x_cpu = x_pred.detach().cpu().float().contiguous()
    x_np = x_cpu.numpy()

    # Export all-atom CIFs & coordinates tensor
    cif_paths: List[str] = []
    for s_i in range(args.n_sample):
        cp = out_dir / f"{prefix}_sample{s_i}.cif"
        write_minimal_mmcif(cp, atom_meta, x_np[s_i], f"{pdb}_{args.arm}_s{s_i}")
        cif_paths.append(str(cp))

    # Select top-1 by Protenix ranking_score (blind!)
    rank_scores = [c.get("ranking_score") if c.get("ranking_score") is not None else -1e9 for c in conf_list]
    top1_idx = int(np.argmax(rank_scores))
    top1_cif = out_dir / f"{prefix}_top1.cif"
    write_minimal_mmcif(top1_cif, atom_meta, x_np[top1_idx], f"{pdb}_{args.arm}_top1")

    coords_pt = out_dir / f"{prefix}_coords.pt"
    torch.save({"coords_f32": x_cpu, "top1_idx": top1_idx, "arm": args.arm, "seed": args.seed}, coords_pt)

    # Optional post-hoc PR-DockQ evaluation (reporting ONLY, never used for steering/selection!)
    posthoc_dockq: Optional[Dict[str, Any]] = None
    if args.eval_dockq and nat_parsed is not None:
        try:
            if str(SCI_DIR) not in sys.path:
                sys.path.insert(0, str(SCI_DIR))
            import exp1_gpu_exact as e1

            pred_stub = {**atom_meta, "xyz": x_np[0].astype(np.float64)}
            res_maps = e1.build_chain_res_maps(pred_stub, nat_parsed, spec["nat_to_pred"])
            per_s_dq = []
            for s_i in range(args.n_sample):
                d = e1.compute_pr_dockq_aligned(
                    pred_stub, x_np[s_i].astype(np.float64), nat_parsed, spec["nat_to_pred"], res_maps, spec["exp_ifaces"]
                )
                per_s_dq.append({k: round(float(v), 4) for k, v in d.items() if isinstance(v, (int, float))})
            dqs = [r["dockq"] for r in per_s_dq]
            posthoc_dockq = {
                "top1_by_rank_idx": top1_idx,
                "top1_dockq": dqs[top1_idx],
                "best_of_n_dockq": max(dqs),
                "mean_dockq": round(float(np.mean(dqs)), 4),
                "per_sample": per_s_dq,
            }
        except Exception as exc:
            posthoc_dockq = {"error": f"{type(exc).__name__}: {exc}"}

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    peak_alloc_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    wall_s = round(time.perf_counter() - t_total0, 3)

    telemetry = {
        "cohort": args.cohort,
        "tid": args.tid,
        "pdb": pdb,
        "arm": args.arm,
        "seed": args.seed,
        "n_sample": args.n_sample,
        "n_step": args.n_step,
        "t_start_frac": args.t_start_frac,
        "t_end_frac": args.t_end_frac,
        "step_lr": args.step_lr,
        "max_step_A": args.max_step_A,
        "n_inner_steps": args.n_inner_steps,
        "use_rna_msa": False,
        "dtype": "fp32",
        "tf32": False,
        "active_terms": list(act_terms),
        "context_meta": ctx.meta,
        "o3p_breaks": geom_audit["o3p_breaks_total"],
        "c15_clashes": geom_audit["c15_clashes_total"],
        "geometry_audit": geom_audit,
        "confidence": conf_list,
        "top1_by_rank_idx": top1_idx,
        "final_energies": final_e_per_sample,
        "posthoc_pr_dockq": posthoc_dockq,
        "grad_norms": wrapper.grad_norms,
        "energy_trace": wrapper.energy_trace,
        "wall_s": wall_s,
        "timing_breakdown_s": {"load_s": load_s, "trunk_s": trunk_s, "diff_s": diff_s, "conf_s": conf_s},
        "peak_vram_mb": peak_vram_mb,
        "peak_alloc_vram_mb": peak_alloc_mb,
        "outputs": {"cifs": cif_paths, "top1_cif": str(top1_cif), "coords_pt": str(coords_pt)},
    }

    tel_path = out_dir / f"{prefix}_telemetry.json"
    tel_path.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")

    print(
        f"[TRACK1] {args.cohort} {args.tid} ({pdb}) arm={args.arm} seed={args.seed} | "
        f"o3p_breaks={geom_audit['o3p_breaks_total']} (max={geom_audit['o3p_max_A']}A) "
        f"c15={geom_audit['c15_clashes_total']} | "
        f"wall={wall_s:.1f}s (diff={diff_s:.1f}s) peak_vram={peak_vram_mb:.0f}MB"
        + (
            f" | posthoc_DockQ top1={posthoc_dockq['top1_dockq']:.4f} best={posthoc_dockq['best_of_n_dockq']:.4f}"
            if isinstance(posthoc_dockq, dict) and "top1_dockq" in posthoc_dockq
            else ""
        ),
        flush=True,
    )
    print(f"Saved telemetry -> {tel_path}", flush=True)

    del x_pred, plddt_l, pae_l, pde_l, logits, pc, p_lm, c_l, s_inputs, ss, zz, f
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return telemetry


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Track 1: Diffusion-Time Physics Steering on Raw Protenix-v2 (Zero RNA MSA, FP32)."
    )
    p.add_argument("--cohort", required=True, choices=["C5", "C6"])
    p.add_argument("--tid", required=True, help="Opaque target ID (e.g., T04 for 9VVA, T09 for 9XZQ, T12 for 9V7X)")
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--t-start-frac", type=float, default=0.50)
    p.add_argument("--t-end-frac", type=float, default=0.95)
    p.add_argument("--max-step-A", type=float, default=0.35)
    p.add_argument("--step-lr", type=float, default=0.25)
    p.add_argument("--n-inner-steps", type=int, default=1)
    p.add_argument("--n-sample", type=int, default=5)
    p.add_argument("--n-step", type=int, default=200)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--rfm-p-min", type=float, default=0.50)
    p.add_argument("--xl-bound", type=float, default=12.0)
    p.add_argument("--c2-sym", nargs="?", const="on", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--cache-trunk", action="store_true", help="Cache deterministic FP32 M0 trunk tensors across arms.")
    p.add_argument("--no-eval-dockq", dest="eval_dockq", action="store_false", default=True)
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    # Term weight overrides
    p.add_argument("--w-elec", type=float, default=1.0)
    p.add_argument("--w-pi", type=float, default=1.0)
    p.add_argument("--w-hb", type=float, default=1.0)
    p.add_argument("--w-clash", type=float, default=15.0)
    p.add_argument("--w-o3p", type=float, default=30.0)
    p.add_argument("--w-rfm", type=float, default=8.0)
    p.add_argument("--w-xl", type=float, default=35.0)
    p.add_argument("--w-saxs", type=float, default=2500.0)
    p.add_argument("--w-c2", type=float, default=25.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_protenix_steering(args)


if __name__ == "__main__":
    main()
