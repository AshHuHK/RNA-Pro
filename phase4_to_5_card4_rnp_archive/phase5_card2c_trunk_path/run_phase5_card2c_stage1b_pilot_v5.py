#!/usr/bin/env python3
"""Phase 5 Card #2C Stage-1b Pilot Runner v5: Same-Model Protenix-v2 Trunk `Δz` Functional Coupling Probe.

Preserves v1 (`ef5c6cb5`), v2 (`996bba92`), v3 (`0832d98d`), v4 (`2a0fa3d5`), their smoke reports, and
both prior technical failure archives (`stage1b_9N9C_u_blind_locked/RUN_FAILED.json` `1c7cb23a` and
`stage1b_9N9C_u_blind_locked_v4/RUN_FAILED.json` `a56541fd`) strictly unmodified at `0444`.
Implements Pre-Lock v2 (`06c339b5`) + Errata v2.1 (`3db4cb6e`) + prospective Errata v2.2 (`8de49785`,
Codex #1 §119) narrow L79 numerical parity update ONLY:
  1. Per-bin floored FP32 binade spacing `h_b = ldexp(1.0, frexp(max(1.0, |R_pb|)).exp - 24)` directly
     from FP64 `R`, enforcing simultaneously for all `(p, d, b)` and all 3 residuals `E ∈ {A-R, F-R, A-F}`:
     `|E_b|/S_p <= 1e-5`, `|E_b| <= 5e-4`, and `|E_b| <= max(5e-5, 32 * h_b)`.
  2. Three-way FP64 softmax subset-probability gate on fixed `bin_mask`:
     `|q(A)-q(R)|, |q(F)-q(R)|, |q(A)-q(F)| <= 1e-4`.
  3. Parallel reporting of `legacy_1e6_passed`, `v2_1_abs_5e5_passed`, `v2_1_full_passed`, separate
     worst abs/floored-norm/local-ratio/prob locations, centered diffs, and non-sensitive `context`
     (`packet_id`, `arm_id`, `site`, `is_r2_repeat`) on BOTH success and finite-exceedance `RUN_FAILED.json`.
  4. `compute_r3_audit` independently re-verifies raw parity numerical fields, local limits, and R2
     first-run consistency (no blind boolean trust); all other pre-locked protocols/gates untouched.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Deterministic FP32 environment setup BEFORE importing PyTorch / Protenix
os.environ.setdefault("LAYERNORM_TYPE", "torch")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import biotite
import numpy as np
import scipy
from scipy.spatial import cKDTree
import torch
import torch.nn as nn

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
C2C = ROOT / "RFM_rnp_exec" / "phase5_card2c_trunk_path"

for _p in (str(PROTENIX_ROOT), str(P3D), str(P4D), str(P5D), str(C2A), str(C2B), str(C2C)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_em_ops import same_type_nonlocal_pair_set
from protenix.model import sample_confidence
from protenix.model.modules.confidence import ConfidenceHead
from protenix.model.modules.diffusion import DiffusionModule
from protenix.model.modules.embedders import RelativePositionEncoding
from protenix.model.modules.head import DistogramHead
from protenix.model.modules.pairformer import PairformerBlock
from protenix.model.protenix import update_input_feature_dict
from sparse_dist_ops import CopySymmetricDistancePotential, CopySymmetricRestraint

# ---------------------------------------------------------------------------
# Frozen Constants & Approved Historical Anchors (Verified ONLY in Real GPU Mode!)
# ---------------------------------------------------------------------------

SELECTED_9N9C_OIDS: Tuple[str, ...] = ("pkt_01", "pkt_03", "pkt_04", "pkt_06")
R2_REPEAT_OID: str = "pkt_01"
STAGE1B_ARMS: Tuple[str, ...] = (
    "M1_Row63",
    "M1_Null192",
    "M1_Antisym",
    "M2_PreCyc9_Row63",
    "M2_PreCyc9_Null192",
)
ALL_EVAL_ARMS: Tuple[str, ...] = ("Base_U_Replay",) + STAGE1B_ARMS

ATOM_REF_KEYS: Tuple[str, ...] = (
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "atom_to_token_idx",
    "d_lm",
    "v_lm",
)

REQUIRED_CONF_KEYS: Tuple[str, ...] = ("ranking_score", "iptm", "ptm", "gpde", "plddt", "has_clash")
BUNDLE_SCHEMA_V3 = "protenix_strict_conditioning_bundle_v3"
REQUIRED_SD_KEYS = frozenset({"s_inputs", "s_trunk", "zz", "logits", "pair_z", "p_lm", "c_l"})
NOISE_TAPE_4KEYS: Tuple[str, ...] = ("eps", "eps0", "rotation", "translation")

EXPECTED_REAL_ANCHORS: Dict[str, Any] = {
    "prelock_v2_sha256": "06c339b5d203c2cabe6549389a2ce1e3f0fcc4cb92622fa170f106bbce6ed42e",
    "prelock_errata_v2_1_sha256": "3db4cb6eee58cf67c75bf2bde529dd65e69ed6862fdb11e7aff23b143908e99c",
    "prelock_errata_v2_2_sha256": "8de49785a7de754cc117c42e73a20757dfabdfd4f89653bf111d61895219b876",
    "base_ckpt_sha256": "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "blind_packets_sha256": "260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4",
    "stage1_9n9c_lock_sha256": "07e6ca000d194a5b78664e411ce3ccfaa19be48d7b03d1d4743854aa712b9899",
    "stage1c_9n9c_lock_sha256": "cf99e847b99d4227e5907fcc37dbeccd98673813204cfea9c5e18fa81bd7fbe4",
    "stage1_coords_pt_sha256": "6d74c0acf165f1eaa2753e28650d856def5cacea9321240eeffbccb92d49d302",
    "unified_feature_sha256": "40a19b857ad2b9ebb637989647c8eefcd44d77a44580445b365c68606c621f3f",
    "topology_sha256": "da0ceba0d2d089323ef9faf55e53071105269c456dda301b528531eebce1de2b",
    "msa_tape_sha": "680473ad5334a98c06858d1aab566c2aef1bc9708148ee3e5f9ff5ef253d9a29",
    "tape5_sha256": "9fa46aa9ecebdfb6c948647ed9c43ddb7cb7c244d5d0bf905cadce5f2b41b08a",
    "trunk_target_key": "c2b_s1_9N9C_off",
    "msa_seed_tag": "s=20261228",
    "base_seed": 202628100,
    "stage1_fixed_top1_idx": 2,
    "n_tokens": 823,
    "n_atoms": 8016,
}

# Pre-locked optimization & gate parameters (`06c339b5`)
TAU_CAP = 3.0
ADAM_STEPS = 200
ADAM_LR = 0.1
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
L2_REG_WEIGHT = 1e-3
LOG_EPS = 1e-6
HUBER_DELTA_A = 4.0
DISTOGRAM_UPPER_A = 18.0
CLOSE_CONTACT_CUTOFF_A = 1.5
GATE_MIN_REL_DROP = 0.20
GATE_MIN_PKT_WINS = 3
GATE_MAX_RMSD_MEAN20 = 2.5
GATE_MAX_CHAIN_RMSD_MEAN20 = 3.0
GATE_MAX_ADDED_SN_MEAN20 = 3.0
GATE_MAX_ADDED_SN_POS_COUNT = 10
GATE_MAX_PR_LT15_ADDED_MEAN20 = 3.0
GPU_CANCEL_TOL = 5e-4
SMOKE_CANCEL_TOL = 1e-5
PARITY_V2_2_FLOORED_NORM_TOL = 1e-5
PARITY_V2_2_ABS_CAP_TOL = 5e-4
PARITY_V2_2_LOCAL_FLOOR_TOL = 5e-5
PARITY_V2_2_LOCAL_SPACING_MULT = 32.0
PARITY_V2_2_PROXY_PROB_TOL = 1e-4
PARITY_V2_1_ABS_TOL = 5e-5
PARITY_LEGACY_1E6_TOL = 1e-6

# ---------------------------------------------------------------------------
# Basic Helpers, Strict-Finite JSON, Hashing & Deterministic Environment
# ---------------------------------------------------------------------------


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is forbidden for Stage-1b v5 runner.")


def _require_nobody_uid() -> None:
    uid = os.getuid()
    if uid != 65534:
        raise PermissionError(f"Must run as OS user nobody (UID 65534), got uid={uid}")


def _require_non_overwrite(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")


def strict_json_dumps(obj: Any) -> str:
    """Strictly finite JSON serializer (rejects NaN / +Inf / -Inf)."""
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_exclusive_file_bytes(path: Path, data: bytes) -> None:
    """Atomically create a new file via O_CREAT|O_EXCL (fails closed if file or symlink exists)."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def seed_all_rngs(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    _require(isinstance(t, torch.Tensor), f"Expected Tensor, got {type(t).__name__}")
    h = hashlib.sha256()
    tc = t.detach().cpu().contiguous()
    h.update(str(tuple(tc.shape)).encode("ascii"))
    h.update(str(tc.dtype).encode("ascii"))
    h.update(tc.numpy().tobytes())
    return h.hexdigest()


def sha256_tape4_compat(tape: Mapping[str, torch.Tensor]) -> str:
    """Bit-exact SHA-256 matching Stage-1/1c `sha256_tensor_dict` over `{eps, eps0, rotation, translation}`."""
    h = hashlib.sha256()
    for k in sorted(NOISE_TAPE_4KEYS):
        _require(k in tape and isinstance(tape[k], torch.Tensor), f"Missing noise tape tensor: {k}")
        t = tape[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def sha256_state_dict_modules(modules: Mapping[str, nn.Module]) -> str:
    h = hashlib.sha256()
    for mname in sorted(modules.keys()):
        sd = modules[mname].state_dict()
        for k in sorted(sd.keys()):
            h.update(f"{mname}.{k}".encode("ascii"))
            h.update(sha256_tensor(sd[k]).encode("ascii"))
    return h.hexdigest()


def _finite_ok(*tensors: torch.Tensor) -> bool:
    return all(bool(torch.isfinite(t).all().item()) for t in tensors)


def _tensor_diff_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
    """Strictly finite JSON-safe tensor diff metrics (zero base denom -> rel_l2_defined=False, rel_l2_diff=None)."""
    _require(a.shape == b.shape, f"Shape mismatch in diff: {tuple(a.shape)} != {tuple(b.shape)}")
    _require(_finite_ok(a, b), "Non-finite tensor in diff")
    d = (a.detach().to(torch.float64) - b.detach().to(torch.float64)).abs()
    max_abs = float(d.max().item()) if d.numel() > 0 else 0.0
    l2_diff = float(torch.linalg.vector_norm(d).item()) if d.numel() > 0 else 0.0
    l2_base = float(torch.linalg.vector_norm(b.detach().to(torch.float64)).item()) if b.numel() > 0 else 0.0
    if l2_base > 0.0:
        rel_l2: Optional[float] = float(l2_diff / l2_base)
        rel_defined = True
    elif l2_diff == 0.0:
        rel_l2 = 0.0
        rel_defined = True
    else:
        rel_l2 = None
        rel_defined = False
    return {
        "max_abs_diff": max_abs,
        "l2_diff": l2_diff,
        "l2_base": l2_base,
        "rel_l2_diff": rel_l2,
        "rel_l2_defined": rel_defined,
    }


def decode_atom_names(ref_atom_name_chars: torch.Tensor) -> List[str]:
    arr = ref_atom_name_chars.detach().cpu().numpy()
    idx = arr.argmax(-1)
    return ["".join(chr(int(c) + 32) if int(c) > 0 else "" for c in row).strip() for row in idx]


def collect_runtime_versions() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "biotite": str(biotite.__version__),
    }


# ---------------------------------------------------------------------------
# 1. Atom-to-Token Polymer Masks & Packet/Atom/Token Resolution
# ---------------------------------------------------------------------------


def derive_token_polymer_masks(feat: Mapping[str, torch.Tensor], n_tokens: int) -> Dict[str, Any]:
    """Derive token-level `token_is_protein` and `token_is_rna` strictly from atom-level masks
    (`featurizer.py:532-553`) via `atom_to_token_idx`, verifying intra-token consistency,
    mutual exclusivity, and complete token coverage (zero hardcoded 730/93 splits)."""
    _require(n_tokens > 0, f"n_tokens must be > 0, got {n_tokens}")
    a2t = feat["atom_to_token_idx"].detach().cpu().long()
    is_p = feat["is_protein"].detach().cpu().bool()
    is_r = feat["is_rna"].detach().cpu().bool()
    is_d = feat["is_dna"].detach().cpu().bool() if "is_dna" in feat else torch.zeros_like(is_p)
    is_l = feat["is_ligand"].detach().cpu().bool() if "is_ligand" in feat else torch.zeros_like(is_p)

    n_atoms = int(a2t.numel())
    _require(n_atoms > 0, "Empty atom_to_token_idx")
    _require(
        is_p.shape == (n_atoms,) and is_r.shape == (n_atoms,) and is_d.shape == (n_atoms,) and is_l.shape == (n_atoms,),
        "Atom-level polymer masks must match [N_atom]",
    )
    _require(int(a2t.min().item()) >= 0 and int(a2t.max().item()) < n_tokens, "atom_to_token_idx out of range")
    _require(not bool((is_p & is_r).any().item()), "Atom marked as both protein and RNA")
    type_sum = is_p.int() + is_r.int() + is_d.int() + is_l.int()
    _require(bool((type_sum == 1).all().item()), "Every atom must have exactly one polymer/ligand type flag")

    a2t_np = a2t.numpy()
    p_np = is_p.numpy()
    r_np = is_r.numpy()
    d_np = is_d.numpy()
    l_np = is_l.numpy()

    tok_counts = np.bincount(a2t_np, minlength=n_tokens)
    _require(bool((tok_counts > 0).all()), f"Uncovered token(s) with 0 atoms: {np.where(tok_counts == 0)[0].tolist()}")

    p_cnt = np.bincount(a2t_np, weights=p_np.astype(np.int64), minlength=n_tokens)
    r_cnt = np.bincount(a2t_np, weights=r_np.astype(np.int64), minlength=n_tokens)
    d_cnt = np.bincount(a2t_np, weights=d_np.astype(np.int64), minlength=n_tokens)
    l_cnt = np.bincount(a2t_np, weights=l_np.astype(np.int64), minlength=n_tokens)

    for tname, cnt in (("protein", p_cnt), ("rna", r_cnt), ("dna", d_cnt), ("ligand", l_cnt)):
        mixed = np.where((cnt > 0) & (cnt < tok_counts))[0]
        _require(len(mixed) == 0, f"Inconsistent intra-token {tname} flags on token(s): {mixed.tolist()[:10]}")

    tok_p = torch.from_numpy(p_cnt == tok_counts)
    tok_r = torch.from_numpy(r_cnt == tok_counts)
    tok_other = torch.from_numpy((d_cnt == tok_counts) | (l_cnt == tok_counts))

    _require(not bool((tok_p & tok_r).any().item()), "Token marked as both protein and RNA")
    _require(
        int(tok_p.sum().item()) + int(tok_r.sum().item()) + int(tok_other.sum().item()) == n_tokens,
        "Token polymer masks fail full partition coverage",
    )
    n_prot_tok = int(tok_p.sum().item())
    n_rna_tok = int(tok_r.sum().item())
    _require(n_prot_tok > 0 and n_rna_tok > 0, f"Expected both protein and RNA tokens, got prot={n_prot_tok}, rna={n_rna_tok}")

    return {
        "token_is_protein": tok_p,
        "token_is_rna": tok_r,
        "token_is_other": tok_other,
        "n_tokens": int(n_tokens),
        "n_atoms": int(n_atoms),
        "n_prot_tokens": n_prot_tok,
        "n_rna_tokens": n_rna_tok,
        "n_other_tokens": int(tok_other.sum().item()),
        "n_cross_unordered_pairs": int(n_prot_tok * n_rna_tok),
        "n_cross_directed_pairs": int(2 * n_prot_tok * n_rna_tok),
    }


def compute_rms_cross_f64(
    z: torch.Tensor,
    token_is_protein: torch.Tensor,
    token_is_rna: torch.Tensor,
) -> float:
    _require(z.ndim == 3 and z.shape[0] == z.shape[1], f"Expected z [N, N, C], got {tuple(z.shape)}")
    _require(_finite_ok(z), "Non-finite z in compute_rms_cross_f64")
    idx_p = torch.nonzero(token_is_protein.to(z.device), as_tuple=False).squeeze(-1)
    idx_r = torch.nonzero(token_is_rna.to(z.device), as_tuple=False).squeeze(-1)
    _require(idx_p.numel() > 0 and idx_r.numel() > 0, "Empty prot or rna token index set")
    z_pr = z[idx_p][:, idx_r].detach().to(torch.float64)
    z_rp = z[idx_r][:, idx_p].detach().to(torch.float64)
    mean_sq = 0.5 * (z_pr.square().sum(dim=-1).mean() + z_rp.square().sum(dim=-1).mean())
    rms = float(torch.sqrt(mean_sq).item())
    _require(math.isfinite(rms) and rms > 0.0, f"Invalid rms_cross(z): {rms}")
    return rms


def resolve_packet_tokens_and_potentials(
    packet: Mapping[str, Any],
    *,
    ent_tok: np.ndarray,
    res_tok: np.ndarray,
    a2t: np.ndarray,
    atom_names: Sequence[str],
    distogram_rep_atom_mask: np.ndarray,
    expected_copy_counts: Mapping[int, int],
    expected_n_restraints: Optional[int] = 5,
    expected_denom_k: Optional[float] = 5.0,
) -> Dict[str, Any]:
    restraints_raw = list(packet["restraints"])
    denom_k = float(packet["denom_k"])
    if expected_n_restraints is not None:
        _require(len(restraints_raw) == expected_n_restraints, f"{packet['opaque_id']}: expected {expected_n_restraints} restraints")
    if expected_denom_k is not None:
        _require(abs(denom_k - expected_denom_k) == 0.0, f"{packet['opaque_id']}: expected denom_k={expected_denom_k}")

    atom_lookup: Dict[Tuple[int, int, str], List[int]] = {}
    for ai, aname in enumerate(atom_names):
        ti = int(a2t[ai])
        atom_lookup.setdefault((int(ent_tok[ti]), int(res_tok[ti]), str(aname)), []).append(ai)

    tok_lookup: Dict[Tuple[int, int], List[int]] = {}
    for ti in range(len(ent_tok)):
        tok_lookup.setdefault((int(ent_tok[ti]), int(res_tok[ti])), []).append(ti)

    rep_atom_by_tok: Dict[int, List[int]] = {}
    for ai, flag in enumerate(distogram_rep_atom_mask.tolist()):
        if int(flag) == 1:
            rep_atom_by_tok.setdefault(int(a2t[ai]), []).append(ai)

    ca_c1_restraints: List[CopySymmetricRestraint] = []
    rep_restraints: List[CopySymmetricRestraint] = []
    restraint_pairs_unordered: List[List[Tuple[int, int]]] = []
    u_active_set = set()

    for ri, r in enumerate(restraints_raw):
        ea, ra, aa = int(r["entity_a"]), int(r["res_a"]), str(r["atom_a"])
        eb, rb, ab = int(r["entity_b"]), int(r["res_b"]), str(r["atom_b"])
        upper_A = float(r["upper_A"])
        weight = float(r["weight"])

        atoms_a = tuple(sorted(atom_lookup.get((ea, ra, aa), [])))
        atoms_b = tuple(sorted(atom_lookup.get((eb, rb, ab), [])))
        _require(len(atoms_a) == int(expected_copy_counts[ea]), f"{packet['opaque_id']} r{ri}: atom_a count mismatch")
        _require(len(atoms_b) == int(expected_copy_counts[eb]), f"{packet['opaque_id']} r{ri}: atom_b count mismatch")

        toks_a_from_atoms = tuple(sorted(set(int(a2t[ai]) for ai in atoms_a)))
        toks_b_from_atoms = tuple(sorted(set(int(a2t[bi]) for bi in atoms_b)))
        toks_a_direct = tuple(sorted(tok_lookup.get((ea, ra), [])))
        toks_b_direct = tuple(sorted(tok_lookup.get((eb, rb), [])))
        _require(toks_a_from_atoms == toks_a_direct and len(toks_a_from_atoms) == len(atoms_a), f"{packet['opaque_id']} r{ri}: tok_a mismatch")
        _require(toks_b_from_atoms == toks_b_direct and len(toks_b_from_atoms) == len(atoms_b), f"{packet['opaque_id']} r{ri}: tok_b mismatch")
        _require(set(toks_a_from_atoms).isdisjoint(set(toks_b_from_atoms)), f"{packet['opaque_id']} r{ri}: overlapping token sets")

        rep_a: List[int] = []
        for ti in toks_a_from_atoms:
            cand = rep_atom_by_tok.get(ti, [])
            _require(len(cand) == 1, f"{packet['opaque_id']} r{ri}: token {ti} expected 1 distogram rep atom")
            rep_a.append(cand[0])
        rep_b: List[int] = []
        for ti in toks_b_from_atoms:
            cand = rep_atom_by_tok.get(ti, [])
            _require(len(cand) == 1, f"{packet['opaque_id']} r{ri}: token {ti} expected 1 distogram rep atom")
            rep_b.append(cand[0])

        ca_c1_restraints.append(
            CopySymmetricRestraint(atoms_a=atoms_a, atoms_b=atoms_b, upper_A=upper_A, weight=weight, label=f"r{ri}")
        )
        rep_restraints.append(
            CopySymmetricRestraint(
                atoms_a=tuple(sorted(rep_a)), atoms_b=tuple(sorted(rep_b)), upper_A=upper_A, weight=weight, label=f"r{ri}_rep"
            )
        )

        pairs_r: List[Tuple[int, int]] = []
        for ti in toks_a_from_atoms:
            for tj in toks_b_from_atoms:
                pair = (min(ti, tj), max(ti, tj))
                pairs_r.append(pair)
                u_active_set.add(pair)
        restraint_pairs_unordered.append(sorted(set(pairs_r)))

    u_active = sorted(u_active_set)
    pair_to_idx = {p: idx for idx, p in enumerate(u_active)}
    restraint_pair_indices = [[pair_to_idx[p] for p in plist] for plist in restraint_pairs_unordered]

    return {
        "opaque_id": str(packet["opaque_id"]),
        "n_restraints": len(restraints_raw),
        "denom_k": denom_k,
        "ca_c1_potential": CopySymmetricDistancePotential(
            ca_c1_restraints, kind="huber", huber_delta_A=HUBER_DELTA_A, denom_k=denom_k
        ),
        "rep_atom_potential": CopySymmetricDistancePotential(
            rep_restraints, kind="huber", huber_delta_A=HUBER_DELTA_A, denom_k=denom_k
        ),
        "u_active": u_active,
        "restraint_pair_indices": restraint_pair_indices,
    }


# ---------------------------------------------------------------------------
# 2. Distogram Proxy, Canonical FP64 Bases & Steering Operators (§109 #3 Block-Draw!)
# ---------------------------------------------------------------------------


def get_distogram_proxy_bin_info(
    min_bin: float = 2.3125,
    max_bin: float = 21.6875,
    no_bins: int = 64,
    upper_A: float = DISTOGRAM_UPPER_A,
) -> Dict[str, Any]:
    centers = sample_confidence.get_bin_centers(min_bin, max_bin, no_bins)
    mask = centers <= float(upper_A)
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
    _require(len(idx) > 0, "Empty distogram proxy bin selection")
    if no_bins == 64 and abs(min_bin - 2.3125) < 1e-9 and abs(max_bin - 21.6875) < 1e-9 and abs(upper_A - 18.0) < 1e-9:
        _require(idx == list(range(52)), f"Expected bins 0..51, got {idx[:5]}..{idx[-5:]}")
    return {
        "min_bin": float(min_bin),
        "max_bin": float(max_bin),
        "no_bins": int(no_bins),
        "upper_A": float(upper_A),
        "bin_mask": mask,
        "selected_indices": idx,
        "n_selected_bins": len(idx),
        "last_selected_center_A": float(centers[idx[-1]].item()),
        "first_excluded_center_A": float(centers[idx[-1] + 1].item()) if (idx[-1] + 1 < no_bins) else None,
        "proxy_note": "Fixed get_bin_centers<=18.0 proxy (bins 0..51 on 64-bin config); NOT exact 18.0 A CDF.",
    }


def _center_rows_const_safe_f64(w_raw_f64: torch.Tensor) -> torch.Tensor:
    w0 = w_raw_f64 - w_raw_f64[0:1, :]
    col_max = w0.abs().max(dim=0, keepdim=True).values
    w0 = torch.where(col_max == 0.0, torch.zeros_like(w0), w0)
    return w0 - w0.mean(dim=0, keepdim=True)


def _fix_row_signs_canonical_f64(v_f64: torch.Tensor) -> torch.Tensor:
    out = v_f64.clone()
    for k in range(out.shape[0]):
        row = out[k]
        m = int(torch.argmax(row.abs()).item())
        if float(row[m].item()) < 0.0:
            out[k] = -row
    return out


def build_canonical_subspace_bases(
    w_raw_tensor: torch.Tensor,
    *,
    expect_shape: Optional[Tuple[int, int]] = None,
    expect_rank_raw: Optional[int] = None,
    expect_rank_centered: Optional[int] = None,
) -> Dict[str, Any]:
    _require(w_raw_tensor.ndim == 2, f"Expected 2D W_dist, got {tuple(w_raw_tensor.shape)}")
    n_bins, c_z = int(w_raw_tensor.shape[0]), int(w_raw_tensor.shape[1])
    if expect_shape is not None:
        _require((n_bins, c_z) == expect_shape, f"W_dist shape {(n_bins, c_z)} != expected {expect_shape}")

    w_raw = w_raw_tensor.detach().to(device="cpu", dtype=torch.float64)
    _require(_finite_ok(w_raw), "Non-finite W_dist")
    w_c = _center_rows_const_safe_f64(w_raw)

    eps_f32 = float(torch.finfo(torch.float32).eps)
    _, s_raw, vh_raw = torch.linalg.svd(w_raw, full_matrices=True)
    _, s_c, vh_c = torch.linalg.svd(w_c, full_matrices=True)

    tol_raw = float(s_raw[0].item()) * float(max(n_bins, c_z)) * eps_f32
    tol_c = float(s_c[0].item()) * float(max(n_bins, c_z)) * eps_f32
    rank_raw = int((s_raw > tol_raw).sum().item())
    rank_c = int((s_c > tol_c).sum().item())
    null_dim = c_z - rank_raw

    if expect_rank_raw is not None:
        _require(rank_raw == expect_rank_raw, f"rank_raw {rank_raw} != expected {expect_rank_raw}")
    if expect_rank_centered is not None:
        _require(rank_c == expect_rank_centered, f"rank_centered {rank_c} != expected {expect_rank_centered}")
    _require(rank_raw > 0 and rank_c > 0 and null_dim > 0, f"Degenerate ranks: raw={rank_raw}, c={rank_c}, null={null_dim}")

    v_row_f64 = _fix_row_signs_canonical_f64(vh_c[:rank_c, :])
    v_null_f64 = _fix_row_signs_canonical_f64(vh_raw[rank_raw:, :])

    err_orth_row = float((v_row_f64 @ v_row_f64.T - torch.eye(rank_c, dtype=torch.float64)).abs().max().item())
    err_orth_null = float((v_null_f64 @ v_null_f64.T - torch.eye(null_dim, dtype=torch.float64)).abs().max().item())
    err_wraw_null = float((w_raw @ v_null_f64.T).abs().max().item())
    err_wc_null = float((w_c @ v_null_f64.T).abs().max().item())

    _require(err_orth_row <= 1e-12, f"V_row orthogonality error {err_orth_row}")
    _require(err_orth_null <= 1e-12, f"V_null orthogonality error {err_orth_null}")
    _require(err_wraw_null <= 1e-12, f"W_raw @ V_null.T error {err_wraw_null}")
    _require(err_wc_null <= 1e-12, f"W_c @ V_null.T error {err_wc_null}")

    v_row_f32 = v_row_f64.to(torch.float32)
    v_null_f32 = v_null_f64.to(torch.float32)

    return {
        "n_bins": n_bins,
        "c_z": c_z,
        "rank_raw_fp32_eps": rank_raw,
        "rank_centered_fp32_eps": rank_c,
        "null_raw_dim": null_dim,
        "tol_raw_fp32_eps": tol_raw,
        "tol_centered_fp32_eps": tol_c,
        "v_row_f64": v_row_f64,
        "v_row_f32": v_row_f32,
        "v_null_f64": v_null_f64,
        "v_null_f32": v_null_f32,
        "v_row_f64_sha256": sha256_tensor(v_row_f64),
        "v_row_f32_sha256": sha256_tensor(v_row_f32),
        "v_null_f64_sha256": sha256_tensor(v_null_f64),
        "v_null_f32_sha256": sha256_tensor(v_null_f32),
        "fp64_checks": {
            "max_err_v_row_orth": err_orth_row,
            "max_err_v_null_orth": err_orth_null,
            "max_err_w_raw_v_null": err_wraw_null,
            "max_err_w_centered_v_null": err_wc_null,
        },
    }


def _compute_s_agg(p_proxy: torch.Tensor, restraint_pair_indices: Sequence[Sequence[int]]) -> torch.Tensor:
    vals = []
    for idxs in restraint_pair_indices:
        p_sub = p_proxy[list(idxs)]
        vals.append(1.0 - torch.prod(1.0 - p_sub))
    return torch.stack(vals, dim=0)


def _measure_readout_shift(
    distogram_head: DistogramHead,
    z_base: torch.Tensor,
    z_edit: torch.Tensor,
    u_active: Sequence[Tuple[int, int]],
    restraint_pair_indices: Sequence[Sequence[int]],
    bin_mask: torch.Tensor,
) -> Dict[str, Any]:
    with torch.no_grad():
        l_base = distogram_head(z_base)
        l_edit = distogram_head(z_edit)
        dl_raw = (l_edit - l_base).to(torch.float64)
        dl_cent = dl_raw - dl_raw.mean(dim=-1, keepdim=True)
        mean_shift_raw = dl_raw.mean(dim=-1)

        bm = bin_mask.to(l_base.device)
        p_base_all = torch.softmax(l_base, dim=-1)[..., bm].sum(dim=-1)
        p_edit_all = torch.softmax(l_edit, dim=-1)[..., bm].sum(dim=-1)

        ii = torch.tensor([p[0] for p in u_active], device=l_base.device, dtype=torch.long)
        jj = torch.tensor([p[1] for p in u_active], device=l_base.device, dtype=torch.long)
        p_base_act = p_base_all[ii, jj]
        p_edit_act = p_edit_all[ii, jj]
        s_base = _compute_s_agg(p_base_act, restraint_pair_indices)
        s_edit = _compute_s_agg(p_edit_act, restraint_pair_indices)

    return {
        "max_abs_dlogits_raw_full": float(dl_raw.abs().max().item()),
        "max_abs_dlogits_centered_full": float(dl_cent.abs().max().item()),
        "max_abs_dlogits_raw_active": float(dl_raw[ii, jj].abs().max().item()),
        "max_abs_dlogits_centered_active": float(dl_cent[ii, jj].abs().max().item()),
        "max_abs_bin_mean_shift_active": float(mean_shift_raw[ii, jj].abs().max().item()),
        "max_abs_dp_proxy_full": float((p_edit_all - p_base_all).abs().max().item()),
        "mean_p_proxy_active_base": float(p_base_act.mean().item()),
        "mean_p_proxy_active_edit": float(p_edit_act.mean().item()),
        "s_agg_base": [float(x) for x in s_base.detach().cpu().tolist()],
        "s_agg_edit": [float(x) for x in s_edit.detach().cpu().tolist()],
        "s_agg_mean_base": float(s_base.mean().item()),
        "s_agg_mean_edit": float(s_edit.mean().item()),
    }


def floored_fp32_spacing(ref_val_f64: float) -> float:
    """Floored FP32 binade spacing h_b = 2^(floor(log2(max(1, |R_pb|))) - 23) directly on FP64 |R|.

    Uses math.frexp(max(1.0, |R|)) exponent minus 24 (exact power of 2 in FP64, zero prior FP32
    rounding across power-of-2 binade boundaries). Near zero this is a floored spacing, NOT actual ULP.
    """
    a = max(1.0, abs(float(ref_val_f64)))
    _require(math.isfinite(a), f"Non-finite ref_val_f64 in floored_fp32_spacing: {ref_val_f64}")
    _mant, exp = math.frexp(a)  # a = mant * 2^exp with 0.5 <= mant < 1.0 => floor(log2(a)) = exp - 1
    return math.ldexp(1.0, exp - 24)


class ParityVerificationError(ValueError):
    """Raised when finite active-vs-full parity residuals exceed v2.2 bounds; carries full numerical summary ONLY."""

    def __init__(self, message: str, parity_summary: Dict[str, Any]) -> None:
        super().__init__(message)
        self.parity_summary = parity_summary


def verify_active_vs_full_distogram_parity(
    *,
    distogram_head: DistogramHead,
    dz: torch.Tensor,
    z_edit: torch.Tensor,
    u_active: Sequence[Tuple[int, int]],
    x_ij_act: torch.Tensor,
    x_ji_act: torch.Tensor,
    logits_act: torch.Tensor,
    full_logits_edit: torch.Tensor,
    bin_mask: torch.Tensor,
    parity_context: Optional[Mapping[str, Any]] = None,
    floored_norm_tol: float = PARITY_V2_2_FLOORED_NORM_TOL,
    abs_cap_tol: float = PARITY_V2_2_ABS_CAP_TOL,
    local_floor_tol: float = PARITY_V2_2_LOCAL_FLOOR_TOL,
    local_spacing_mult: float = PARITY_V2_2_LOCAL_SPACING_MULT,
    proxy_prob_tol: float = PARITY_V2_2_PROXY_PROB_TOL,
    v2_1_abs_tol: float = PARITY_V2_1_ABS_TOL,
    legacy_tol: float = PARITY_LEGACY_1E6_TOL,
    enforce_legacy_1e6: bool = False,
) -> Dict[str, Any]:
    """Pre-Lock Errata v2.2 (8de49785, Codex #1 §119) 4-step per-bin floored-spacing & 3-way prob verifier."""
    P = len(u_active)
    _require(P > 0, "Empty u_active in active-vs-full parity check")
    device = z_edit.device
    ii = torch.tensor([p[0] for p in u_active], device=device, dtype=torch.long)
    jj = torch.tensor([p[1] for p in u_active], device=device, dtype=torch.long)

    ctx = {
        "packet_id": str(parity_context["packet_id"]) if parity_context and "packet_id" in parity_context else "UNKNOWN",
        "arm_id": str(parity_context["arm_id"]) if parity_context and "arm_id" in parity_context else "UNKNOWN",
        "site": str(parity_context["site"]) if parity_context and "site" in parity_context else "UNKNOWN",
        "is_r2_repeat": bool(parity_context.get("is_r2_repeat", False)) if parity_context else False,
    }

    # Step 1: Explicit FP32 dtype, elementwise equality, symmetry & outside-mask-zero pre-checks (fail closed!)
    for t_name, t_val in (
        ("dz", dz), ("z_edit", z_edit), ("x_ij_act", x_ij_act),
        ("x_ji_act", x_ji_act), ("logits_act", logits_act), ("full_logits_edit", full_logits_edit),
    ):
        _require(
            isinstance(t_val, torch.Tensor) and t_val.dtype == torch.float32,
            f"Active-vs-full pre-check failed: {t_name} dtype must be torch.float32 (got {getattr(t_val, 'dtype', None)})",
        )
    _require(bool(torch.equal(dz, dz.transpose(0, 1))), "Active-vs-full pre-check failed: dz not exact symmetric")
    n_tok = int(dz.shape[0])
    active_mask = torch.zeros((n_tok, n_tok), device=device, dtype=torch.bool)
    active_mask[ii, jj] = True
    active_mask[jj, ii] = True
    inactive_mask = ~active_mask
    if bool(inactive_mask.any().item()):
        max_inactive = float(dz[inactive_mask].abs().max().item())
        _require(max_inactive == 0.0, f"Active-vs-full pre-check failed: non-zero dz outside active mask ({max_inactive})")
    _require(
        bool(torch.equal(z_edit[ii, jj], x_ij_act)) and bool(torch.equal(z_edit[jj, ii], x_ji_act)),
        "Active-vs-full pre-check failed: z_edit[ii,jj]/[jj,ii] not numerically equal to FP32 active inputs",
    )

    # Step 2: Independent high-precision FP64 reference `R` on identical rounded FP32 operands
    w_f64 = distogram_head.linear.weight.detach().to(device="cpu", dtype=torch.float64)
    b_f64 = (
        distogram_head.linear.bias.detach().to(device="cpu", dtype=torch.float64)
        if distogram_head.linear.bias is not None
        else torch.zeros((w_f64.shape[0],), dtype=torch.float64)
    )
    x_ij_f64 = x_ij_act.detach().to(device="cpu", dtype=torch.float64)
    x_ji_f64 = x_ji_act.detach().to(device="cpu", dtype=torch.float64)
    ref_f64 = (x_ij_f64 @ w_f64.T + b_f64) + (x_ji_f64 @ w_f64.T + b_f64)

    act_f64 = logits_act.detach().to(device="cpu", dtype=torch.float64)
    full_ij_f64 = full_logits_edit[ii, jj].detach().to(device="cpu", dtype=torch.float64)
    full_ji_f64 = full_logits_edit[jj, ii].detach().to(device="cpu", dtype=torch.float64)
    _require(
        _finite_ok(ref_f64, act_f64, full_ij_f64, full_ji_f64),
        "Active-vs-full parity failed: non-finite value in ref_f64, logits_act, or full_logits_edit",
    )
    n_bins = int(ref_f64.shape[-1])
    bm_cpu = bin_mask.detach().to(device="cpu", dtype=torch.bool)
    _require(bm_cpu.ndim == 1 and int(bm_cpu.shape[0]) == n_bins, f"Invalid bin_mask shape {tuple(bm_cpu.shape)} for n_bins={n_bins}")

    # Step 3: Per-(pair, direction) 4-part residual & 3-way fixed-mask subset-probability gate
    q_ref = torch.softmax(ref_f64, dim=-1)[..., bm_cpu].sum(dim=-1)
    q_act = torch.softmax(act_f64, dim=-1)[..., bm_cpu].sum(dim=-1)
    q_full_ij = torch.softmax(full_ij_f64, dim=-1)[..., bm_cpu].sum(dim=-1)
    q_full_ji = torch.softmax(full_ji_f64, dim=-1)[..., bm_cpu].sum(dim=-1)
    _require(_finite_ok(q_ref, q_act, q_full_ij, q_full_ji), "Non-finite FP64 softmax subset probabilities")

    ref_cent = ref_f64 - ref_f64.mean(dim=-1, keepdim=True)
    act_cent = act_f64 - act_f64.mean(dim=-1, keepdim=True)
    full_ij_cent = full_ij_f64 - full_ij_f64.mean(dim=-1, keepdim=True)
    full_ji_cent = full_ji_f64 - full_ji_f64.mean(dim=-1, keepdim=True)
    max_centered_err = {
        "act_minus_ref": float((act_cent - ref_cent).abs().max().item()),
        "full_minus_ref": float(max((full_ij_cent - ref_cent).abs().max().item(), (full_ji_cent - ref_cent).abs().max().item())),
        "act_minus_full": float(max((act_cent - full_ij_cent).abs().max().item(), (act_cent - full_ji_cent).abs().max().item())),
    }

    res_names = ("act_minus_ref", "full_minus_ref", "act_minus_full")
    max_abs = {k: -1.0 for k in res_names}
    max_norm = {k: -1.0 for k in res_names}
    max_local_ratio = {k: -1.0 for k in res_names}
    max_prob = {k: -1.0 for k in res_names}
    worst_abs_loc: Dict[str, Any] = {}
    worst_norm_loc: Dict[str, Any] = {}
    worst_local_loc: Dict[str, Any] = {}
    worst_prob_loc: Dict[str, Any] = {}

    overall_norm_ok = True
    overall_abs_cap_ok = True
    overall_local_ok = True
    overall_prob_ok = True

    for p in range(P):
        r_vec = ref_f64[p]
        a_vec = act_f64[p]
        ref_scale = max(1.0, float(r_vec.abs().max().item()))
        h_vec = torch.tensor([floored_fp32_spacing(float(r_vec[b].item())) for b in range(n_bins)], dtype=torch.float64)
        local_lim_vec = torch.clamp_min(float(local_spacing_mult) * h_vec, float(local_floor_tol))

        qa = float(q_act[p].item())
        qr = float(q_ref[p].item())
        for d_tag, f_vec, qf_t in (("ij", full_ij_f64[p], q_full_ij[p]), ("ji", full_ji_f64[p], q_full_ji[p])):
            qf = float(qf_t.item())
            prob_errs = {
                "act_minus_ref": abs(qa - qr),
                "full_minus_ref": abs(qf - qr),
                "act_minus_full": abs(qa - qf),
            }
            for rn, pe in prob_errs.items():
                if pe > proxy_prob_tol:
                    overall_prob_ok = False
                if pe > max_prob[rn]:
                    max_prob[rn] = pe
                    worst_prob_loc[rn] = {
                        "pair_idx": int(p), "direction": d_tag, "abs_err": pe,
                        "q_act": qa, "q_full": qf, "q_ref": qr,
                    }

            vecs = {
                "act_minus_ref": (a_vec - r_vec).abs(),
                "full_minus_ref": (f_vec - r_vec).abs(),
                "act_minus_full": (a_vec - f_vec).abs(),
            }
            for rn, ev in vecs.items():
                if float(ev.max().item()) > abs_cap_tol:
                    overall_abs_cap_ok = False
                if float((ev / ref_scale).max().item()) > floored_norm_tol:
                    overall_norm_ok = False
                # Direct comparison ev > local_lim_vec avoids division rounding at exact 32*h_b boundary
                if bool((ev > local_lim_vec).any().item()):
                    overall_local_ok = False

                def _make_loc(b_idx: int) -> Dict[str, Any]:
                    ea = float(ev[b_idx].item())
                    hb = float(h_vec[b_idx].item())
                    ll = float(local_lim_vec[b_idx].item())
                    return {
                        "pair_idx": int(p),
                        "direction": d_tag,
                        "bin_idx": int(b_idx),
                        "abs_err": ea,
                        "floored_norm_err": ea / ref_scale,
                        "floored_fp32_spacing_h": hb,
                        "local_limit": ll,
                        "local_ratio": ea / ll,
                        "spacing_multiple_e_over_h": ea / hb,
                        "act_val": float(a_vec[b_idx].item()),
                        "full_val": float(f_vec[b_idx].item()),
                        "ref_val": float(r_vec[b_idx].item()),
                        "ref_scale": ref_scale,
                    }

                b_abs = int(torch.argmax(ev).item())
                e_abs = float(ev[b_abs].item())
                e_norm = e_abs / ref_scale
                if e_abs > max_abs[rn]:
                    max_abs[rn] = e_abs
                    worst_abs_loc[rn] = _make_loc(b_abs)
                if e_norm > max_norm[rn]:
                    max_norm[rn] = e_norm
                    worst_norm_loc[rn] = _make_loc(b_abs)

                loc_ratios = ev / local_lim_vec
                b_loc = int(torch.argmax(loc_ratios).item())
                lr_val = float(loc_ratios[b_loc].item())
                if lr_val > max_local_ratio[rn]:
                    max_local_ratio[rn] = lr_val
                    worst_local_loc[rn] = _make_loc(b_loc)

    legacy_1e6_passed = bool(max_abs["act_minus_full"] <= legacy_tol)
    v2_1_abs_5e5_passed = bool(all(v <= v2_1_abs_tol for v in max_abs.values()))
    v2_1_full_passed = bool(v2_1_abs_5e5_passed and overall_norm_ok)
    v2_2_passed = bool(overall_norm_ok and overall_abs_cap_ok and overall_local_ok and overall_prob_ok)

    summary: Dict[str, Any] = {
        "parity_schema": "active_vs_full_parity_v2_2",
        "context": ctx,
        "passed": v2_2_passed,
        "floored_norm_bound_passed": overall_norm_ok,
        "abs_cap_bound_passed": overall_abs_cap_ok,
        "local_spacing_bound_passed": overall_local_ok,
        "proxy_prob_bound_passed": overall_prob_ok,
        "legacy_1e6_passed": legacy_1e6_passed,
        "v2_1_abs_5e5_passed": v2_1_abs_5e5_passed,
        "v2_1_full_passed": v2_1_full_passed,
        "floored_norm_tol": float(floored_norm_tol),
        "abs_cap_tol": float(abs_cap_tol),
        "local_floor_tol": float(local_floor_tol),
        "local_spacing_mult": float(local_spacing_mult),
        "proxy_prob_tol": float(proxy_prob_tol),
        "v2_1_abs_tol": float(v2_1_abs_tol),
        "legacy_tol": float(legacy_tol),
        "input_dtypes_all_fp32": True,
        "input_fp32_exact_equal": True,
        "dz_exact_symmetric": True,
        "dz_outside_active_mask_exact_zero": True,
        "max_abs_err": max_abs,
        "max_floored_norm_err": max_norm,
        "max_local_ratio": max_local_ratio,
        "max_proxy_prob_err": max_prob,
        "max_centered_err": max_centered_err,
        "worst_abs_location": worst_abs_loc,
        "worst_floored_norm_location": worst_norm_loc,
        "worst_local_ratio_location": worst_local_loc,
        "worst_proxy_prob_location": worst_prob_loc,
        "centered_act_vs_full_max_abs_diff": max_centered_err["act_minus_full"],
        "proxy_prob_act_vs_full_max_abs_diff": max_prob["act_minus_full"],
        "reference_note": (
            "FP64 reference R on identical FP32 operands (x_ij_act, x_ji_act, W, b); "
            "h_b = ldexp(1, frexp(max(1, |R_pb|)).exp - 24) is floored FP32 spacing (not actual ULP near zero); "
            "32 is an engineering limit; 3-way q check is a final-logits diagnostic only."
        ),
    }
    if not v2_2_passed:
        raise ParityVerificationError(
            f"Active-vs-full parity v2.2 failed (context={ctx}, norm_ok={overall_norm_ok}, "
            f"abs_cap_ok={overall_abs_cap_ok}, local_ok={overall_local_ok}, prob_ok={overall_prob_ok}, "
            f"v2_1_5e5={v2_1_abs_5e5_passed}, legacy_1e6={legacy_1e6_passed}, "
            f"max_abs={max_abs}, max_floored_norm={max_norm}, max_local_ratio={max_local_ratio}, "
            f"max_proxy_prob={max_prob}, centered_diff={max_centered_err['act_minus_full']})",
            parity_summary=summary,
        )
    if enforce_legacy_1e6 and not legacy_1e6_passed:
        raise ParityVerificationError(
            f"Active-vs-full legacy 1e-6 check failed (context={ctx}): act_minus_full={max_abs['act_minus_full']} > {legacy_tol}",
            parity_summary=summary,
        )
    return summary


def optimize_row_space_delta_z(
    *,
    distogram_head: DistogramHead,
    z_src: torch.Tensor,
    u_active: Sequence[Tuple[int, int]],
    restraint_pair_indices: Sequence[Sequence[int]],
    denom_k: float,
    bin_mask: torch.Tensor,
    v_row_f32: torch.Tensor,
    rms_cross: float,
    tau: float = TAU_CAP,
    steps: int = ADAM_STEPS,
    lr: float = ADAM_LR,
    enforce_legacy_1e6: bool = False,
    parity_context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    device = z_src.device
    P = len(u_active)
    _require(P > 0, "Empty u_active in optimize_row_space_delta_z")
    cap = float(tau) * float(rms_cross)
    _require(math.isfinite(cap) and cap > 0.0, f"Invalid cap: {cap}")

    ii = torch.tensor([p[0] for p in u_active], device=device, dtype=torch.long)
    jj = torch.tensor([p[1] for p in u_active], device=device, dtype=torch.long)
    z_ij = z_src[ii, jj].detach().clone().to(torch.float32)
    z_ji = z_src[jj, ii].detach().clone().to(torch.float32)
    v_row = v_row_f32.to(device=device, dtype=torch.float32)
    bm = bin_mask.to(device=device)

    c = torch.zeros((P, int(v_row.shape[0])), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([c], lr=float(lr), betas=ADAM_BETAS, eps=ADAM_EPS)

    def _active_loss_and_logits() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v = c @ v_row
        x_ij = z_ij + v
        x_ji = z_ji + v
        logits_act = distogram_head.linear(x_ij) + distogram_head.linear(x_ji)
        p_proxy = torch.softmax(logits_act, dim=-1)[..., bm].sum(dim=-1)
        s_agg = _compute_s_agg(p_proxy, restraint_pair_indices)
        loss_restraint = (-torch.log(s_agg + LOG_EPS)).sum() / float(denom_k)
        loss_reg = L2_REG_WEIGHT * v.square().sum(dim=-1).mean()
        return loss_restraint + loss_reg, logits_act, v, x_ij, x_ji

    with torch.no_grad():
        loss_init_t, _, _, _, _ = _active_loss_and_logits()
        loss_init = float(loss_init_t.item())

    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss, _, _, _, _ = _active_loss_and_logits()
        _require(bool(torch.isfinite(loss).item()), "Non-finite L_opt during Adam")
        loss.backward()
        opt.step()
        with torch.no_grad():
            v_cur = c @ v_row
            norms = torch.linalg.vector_norm(v_cur, dim=-1, keepdim=True)
            over = norms > cap
            if bool(over.any().item()):
                scale = torch.where(over, cap / norms.clamp_min(1e-12), torch.ones_like(norms))
                c.mul_(scale)

    with torch.no_grad():
        loss_final_t, logits_act_final, v_final, x_ij_final, x_ji_final = _active_loss_and_logits()
        loss_final = float(loss_final_t.item())
        norms_final = torch.linalg.vector_norm(v_final, dim=-1)
        max_norm = float(norms_final.max().item())
        _require(max_norm <= cap * (1.0 + 1e-5), f"Hard tau-cap violated: max_norm={max_norm} > cap={cap}")

        dz = torch.zeros_like(z_src, dtype=torch.float32)
        dz[ii, jj] = v_final
        dz[jj, ii] = v_final
        z_edit = z_src + dz

        full_logits_edit = distogram_head(z_edit)
        parity_audit = verify_active_vs_full_distogram_parity(
            distogram_head=distogram_head,
            dz=dz,
            z_edit=z_edit,
            u_active=u_active,
            x_ij_act=x_ij_final,
            x_ji_act=x_ji_final,
            logits_act=logits_act_final,
            full_logits_edit=full_logits_edit,
            bin_mask=bin_mask,
            parity_context=parity_context,
            enforce_legacy_1e6=enforce_legacy_1e6,
        )

    readout = _measure_readout_shift(distogram_head, z_src, z_edit, u_active, restraint_pair_indices, bin_mask)
    return {
        "dz": dz,
        "z_edit": z_edit,
        "v_pairs": v_final.detach().clone(),
        "pair_norms_f32": [float(x) for x in norms_final.detach().cpu().tolist()],
        "cap_A_units": cap,
        "rms_cross": float(rms_cross),
        "max_pair_norm": max_norm,
        "n_capped_pairs": int((norms_final >= cap * (1.0 - 1e-4)).sum().item()),
        "loss_opt_init": loss_init,
        "loss_opt_final": loss_final,
        "active_vs_full_parity_v2_2": parity_audit,
        "active_vs_full_logits_parity_max_abs": parity_audit["max_abs_err"]["act_minus_full"],
        "dz_sha256": sha256_tensor(dz),
        "readout_at_injection": readout,
    }


def deterministic_null_seed(target_key: str, packet_id: str, site_tag: str) -> int:
    digest = hashlib.sha256(f"card2c_stage1b_null192|{target_key}|{packet_id}|{site_tag}".encode("ascii")).hexdigest()
    return int(digest[:8], 16)


def construct_null_delta_z(
    *,
    distogram_head: DistogramHead,
    z_src: torch.Tensor,
    u_active: Sequence[Tuple[int, int]],
    restraint_pair_indices: Sequence[Sequence[int]],
    bin_mask: torch.Tensor,
    v_row_pairs: torch.Tensor,
    v_null_f64: torch.Tensor,
    target_key: str,
    packet_id: str,
    site_tag: str,
    cap: float,
    cancel_tol: float,
) -> Dict[str, Any]:
    """Deterministic `Null192` symmetric perturbation strictly in `ker(W_raw)`.

    Per Pre-Lock v2 L87-90 & Codex #1 §109 #3: draws the ENTIRE `[P, null_dim]` FP64 Gaussian block
    upfront in sorted `U_active` order BEFORE applying per-row target norms (including zero-norm rows),
    so zeroing any row `p` leaves all other rows `q != p` BIT-FOR-BIT identical under the same seed!
    """
    device = z_src.device
    P = len(u_active)
    null_dim = int(v_null_f64.shape[0])
    c_z = int(v_null_f64.shape[1])
    seed = deterministic_null_seed(target_key, packet_id, site_tag)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Full block draw upfront — completely independent of v_row_pairs norms!
    g_block = torch.randn((P, null_dim), generator=gen, dtype=torch.float64)

    v_row_cpu = v_row_pairs.detach().cpu().to(torch.float32)
    v_null_list: List[torch.Tensor] = []
    n_zero_norm = 0
    for p in range(P):
        r_p = float(torch.linalg.vector_norm(v_row_cpu[p].to(torch.float64)).item())
        if r_p <= 1e-12:
            v_null_list.append(torch.zeros((c_z,), dtype=torch.float32))
            n_zero_norm += 1
            continue
        g_row = g_block[p]
        gn = float(torch.linalg.vector_norm(g_row).item())
        attempt = 0
        while gn <= 1e-12:
            # Independent per-row fallback seed so degenerate row never shifts other rows
            fb_seed = int(hashlib.sha256(f"fb|{seed}|{p}|{attempt}".encode("ascii")).hexdigest()[:8], 16)
            g_row = torch.randn((null_dim,), generator=torch.Generator(device="cpu").manual_seed(fb_seed), dtype=torch.float64)
            gn = float(torch.linalg.vector_norm(g_row).item())
            attempt += 1
        u_p = (g_row / gn) @ v_null_f64
        v_null_list.append((u_p * r_p).to(torch.float32))

    v_null_pairs = torch.stack(v_null_list, dim=0).to(device=device, dtype=torch.float32)
    norms_row = torch.linalg.vector_norm(v_row_pairs.detach().to(torch.float32), dim=-1)
    norms_null = torch.linalg.vector_norm(v_null_pairs, dim=-1)
    abs_diffs = (norms_null - norms_row).abs()
    rel_diffs = abs_diffs / torch.clamp_min(norms_row, 1.0)
    max_abs_norm_diff = float(abs_diffs.max().item()) if P > 0 else 0.0
    max_rel_norm_diff = float(rel_diffs.max().item()) if P > 0 else 0.0
    max_null_norm = float(norms_null.max().item()) if P > 0 else 0.0

    _require(max_rel_norm_diff <= 1e-5, f"Null192 FP32 norm-match failed: max_rel_diff={max_rel_norm_diff}")
    _require(max_null_norm <= cap * (1.0 + 1e-5), f"Null192 cap violated: {max_null_norm} > {cap}")

    ii = torch.tensor([p[0] for p in u_active], device=device, dtype=torch.long)
    jj = torch.tensor([p[1] for p in u_active], device=device, dtype=torch.long)
    dz = torch.zeros_like(z_src, dtype=torch.float32)
    dz[ii, jj] = v_null_pairs
    dz[jj, ii] = v_null_pairs
    _require(bool(torch.equal(dz, dz.transpose(0, 1))), "Null192 dz not exact symmetric")
    z_edit = z_src + dz

    readout = _measure_readout_shift(distogram_head, z_src, z_edit, u_active, restraint_pair_indices, bin_mask)
    entry_cancel_ok = bool(
        readout["max_abs_dlogits_raw_full"] <= cancel_tol and readout["max_abs_dlogits_centered_full"] <= cancel_tol
    )
    _require(entry_cancel_ok, f"Null192 injection-site readout cancellation exceeded tol={cancel_tol}: {readout}")
    return {
        "dz": dz,
        "z_edit": z_edit,
        "v_pairs": v_null_pairs.detach().clone(),
        "seed_null": int(seed),
        "n_zero_norm_pairs": int(n_zero_norm),
        "max_abs_norm_diff_f32": max_abs_norm_diff,
        "max_rel_norm_diff_f32": max_rel_norm_diff,
        "entry_cancel_tol": float(cancel_tol),
        "entry_cancel_passed": entry_cancel_ok,
        "dz_sha256": sha256_tensor(dz),
        "readout_at_injection": readout,
    }


def construct_antisym_delta_z(
    *,
    distogram_head: DistogramHead,
    z_src: torch.Tensor,
    u_active: Sequence[Tuple[int, int]],
    restraint_pair_indices: Sequence[Sequence[int]],
    bin_mask: torch.Tensor,
    v_row_pairs: torch.Tensor,
    token_is_protein: torch.Tensor,
    token_is_rna: torch.Tensor,
    cancel_tol: float,
) -> Dict[str, Any]:
    device = z_src.device
    prot_np = token_is_protein.detach().cpu().numpy()
    rna_np = token_is_rna.detach().cpu().numpy()

    dz = torch.zeros_like(z_src, dtype=torch.float32)
    for p, (i0, j0) in enumerate(u_active):
        if bool(prot_np[i0]) and bool(rna_np[j0]):
            a, b = i0, j0
        elif bool(prot_np[j0]) and bool(rna_np[i0]):
            a, b = j0, i0
        else:
            a, b = min(i0, j0), max(i0, j0)
        vp = v_row_pairs[p].detach().to(device=device, dtype=torch.float32)
        dz[a, b] = vp
        dz[b, a] = -vp

    _require(bool(torch.equal(dz, -dz.transpose(0, 1))), "Antisym dz not exact antisymmetric")
    ii = torch.tensor([p[0] for p in u_active], device=device, dtype=torch.long)
    jj = torch.tensor([p[1] for p in u_active], device=device, dtype=torch.long)
    norms_row = torch.linalg.vector_norm(v_row_pairs.detach().to(torch.float32), dim=-1)
    norms_ab = torch.linalg.vector_norm(dz[ii, jj], dim=-1)
    norms_ba = torch.linalg.vector_norm(dz[jj, ii], dim=-1)
    max_norm_diff = float(max((norms_ab - norms_row).abs().max().item(), (norms_ba - norms_row).abs().max().item()))
    _require(max_norm_diff == 0.0, f"Antisym norm mismatch: {max_norm_diff}")

    z_edit = z_src + dz
    readout = _measure_readout_shift(distogram_head, z_src, z_edit, u_active, restraint_pair_indices, bin_mask)
    entry_cancel_ok = bool(
        readout["max_abs_dlogits_raw_full"] <= cancel_tol and readout["max_abs_dlogits_centered_full"] <= cancel_tol
    )
    _require(entry_cancel_ok, f"Antisym readout cancellation exceeded tol={cancel_tol}: {readout}")
    return {
        "dz": dz,
        "z_edit": z_edit,
        "max_abs_norm_diff_f32": max_norm_diff,
        "entry_cancel_tol": float(cancel_tol),
        "entry_cancel_passed": entry_cancel_ok,
        "dz_sha256": sha256_tensor(dz),
        "readout_at_injection": readout,
    }


# ---------------------------------------------------------------------------
# 3. BranchEvidence, StrictConditioningBundle v3, Tier A & Tier B
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchEvidence:
    """External immutable trunk-branch authority minted directly from raw `(s_inputs, ss, zz)` outputs."""

    arm_id: str
    intervention_site: str  # "none" | "M1_post_trunk" | "M2_pre_cyc9"
    packet_id: str
    expected_s_inputs_sha: str
    expected_s_trunk_sha: str
    expected_source_z_sha: str
    expected_s_cur_cyc9_sha: Optional[str] = None
    expected_z_post_edited_sha: Optional[str] = None


def mint_branch_evidence(
    *,
    arm_id: str,
    intervention_site: str,
    packet_id: str,
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    zz: torch.Tensor,
    s_cur_cyc9: Optional[torch.Tensor] = None,
    z_post_edited: Optional[torch.Tensor] = None,
) -> BranchEvidence:
    _require(intervention_site in ("none", "M1_post_trunk", "M2_pre_cyc9"), f"Invalid intervention_site: {intervention_site}")
    for name, t in (("s_inputs", s_inputs), ("s_trunk", s_trunk), ("zz", zz)):
        _require(isinstance(t, torch.Tensor) and _finite_ok(t), f"Invalid/non-finite {name}")
        _require(not t.is_inference(), f"Inference-mode tensor forbidden for {name} (lacks normal _version guard)")
    if intervention_site == "M2_pre_cyc9":
        _require(s_cur_cyc9 is not None and z_post_edited is not None, "M2 BranchEvidence requires s_cur_cyc9 & z_post_edited")
        _require(_finite_ok(s_cur_cyc9, z_post_edited), "Non-finite M2 Cycle-9 entry tensors")
        _require(not s_cur_cyc9.is_inference() and not z_post_edited.is_inference(), "Inference tensor in M2 entry")
        return BranchEvidence(
            arm_id=arm_id, intervention_site=intervention_site, packet_id=packet_id,
            expected_s_inputs_sha=sha256_tensor(s_inputs),
            expected_s_trunk_sha=sha256_tensor(s_trunk),
            expected_source_z_sha=sha256_tensor(zz),
            expected_s_cur_cyc9_sha=sha256_tensor(s_cur_cyc9),
            expected_z_post_edited_sha=sha256_tensor(z_post_edited),
        )
    return BranchEvidence(
        arm_id=arm_id, intervention_site=intervention_site, packet_id=packet_id,
        expected_s_inputs_sha=sha256_tensor(s_inputs),
        expected_s_trunk_sha=sha256_tensor(s_trunk),
        expected_source_z_sha=sha256_tensor(zz),
    )


def hash_relp_feature(relp: torch.Tensor) -> str:
    return sha256_tensor(relp)


def hash_atom_ref_features(feat: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    for k in ATOM_REF_KEYS:
        h.update(k.encode("ascii"))
        h.update(sha256_tensor(feat[k]).encode("ascii"))
    pi = feat["pad_info"]
    for pk in sorted(pi.keys()):
        v = pi[pk]
        h.update(f"pad_info.{pk}".encode("ascii"))
        if isinstance(v, torch.Tensor):
            h.update(sha256_tensor(v).encode("ascii"))
        else:
            h.update(repr(v).encode("ascii"))
    return h.hexdigest()


def _assert_normal_version_counter(name: str, t: torch.Tensor) -> int:
    _require(isinstance(t, torch.Tensor), f"{name} is not a Tensor")
    _require(not t.is_inference(), f"Inference-mode tensor rejected for {name} (version counter unavailable)")
    ver = getattr(t, "_version", None)
    _require(type(ver) is int and ver >= 0, f"Invalid PyTorch _version counter on {name}: {ver!r}")
    return ver


def build_strict_conditioning_bundle_v3(
    *,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    zz: torch.Tensor,
    base_s_trunk: torch.Tensor,
    arm_id: str,
    intervention_site: str,
    packet_id: str,
    target_key: str,
    msa_tape_sha: str,
    model_params_sha: str,
    code_version_sha: str,
    noise_schedule_sha: str,
    s_cur_cyc9: Optional[torch.Tensor] = None,
    z_post_edited: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    for nm, t in (("s_inputs", s_inputs), ("s_trunk", s_trunk), ("zz", zz)):
        _assert_normal_version_counter(nm, t)
        _require(_finite_ok(t), f"Non-finite input {nm} during bundle build")

    with torch.no_grad():
        logits = distogram_head(zz)
        pair_z = diffusion_module.diffusion_conditioning.prepare_cache(feat["relp"], zz, False)
        req_keys = ATOM_REF_KEYS + ("pad_info",)
        p_lm, c_l = diffusion_module.atom_attention_encoder.prepare_cache(
            **{k: feat[k] for k in req_keys}, r_l=True, z=pair_z, inplace_safe=False
        )

    for nm, t in (("logits", logits), ("pair_z", pair_z), ("p_lm", p_lm), ("c_l", c_l)):
        _assert_normal_version_counter(nm, t)
        _require(_finite_ok(t), f"Non-finite derived tensor {nm} during bundle build")

    ss_diff_vs_base = _tensor_diff_metrics(s_trunk, base_s_trunk)["max_abs_diff"]
    prov: Dict[str, Any] = {
        "arm_id": str(arm_id),
        "intervention_site": str(intervention_site),
        "packet_id": str(packet_id),
        "target_key": str(target_key),
        "msa_tape_sha": str(msa_tape_sha),
        "model_params_sha": str(model_params_sha),
        "code_version_sha": str(code_version_sha),
        "noise_schedule_sha": str(noise_schedule_sha),
        "relp_sha": hash_relp_feature(feat["relp"]),
        "atom_ref_feats_sha": hash_atom_ref_features(feat),
        "s_inputs_sha": sha256_tensor(s_inputs),
        "s_trunk_sha": sha256_tensor(s_trunk),
        "source_z_sha": sha256_tensor(zz),
        "logits_sha": sha256_tensor(logits),
        "pair_z_sha": sha256_tensor(pair_z),
        "p_lm_sha": sha256_tensor(p_lm),
        "c_l_sha": sha256_tensor(c_l),
        "ss_diff_vs_base_max_abs": float(ss_diff_vs_base),
        "is_ss_distinct_from_base": bool(ss_diff_vs_base > 0.0),
        "shapes_dtypes": {
            k: {"shape": list(t.shape), "dtype": str(t.dtype)}
            for k, t in [
                ("s_inputs", s_inputs), ("s_trunk", s_trunk), ("zz", zz),
                ("logits", logits), ("pair_z", pair_z), ("p_lm", p_lm), ("c_l", c_l),
            ]
        },
    }
    if intervention_site == "M2_pre_cyc9":
        _require(s_cur_cyc9 is not None and z_post_edited is not None, "M2 bundle requires Cycle-9 entry tensors")
        prov["s_cur_cyc9_sha"] = sha256_tensor(s_cur_cyc9)
        prov["z_post_edited_sha"] = sha256_tensor(z_post_edited)

    return {
        "schema": BUNDLE_SCHEMA_V3,
        "provenance": prov,
        "tensors": {"logits": logits, "pair_z": pair_z, "p_lm": p_lm, "c_l": c_l},
    }


def _check_shape_dtype_entry(sd_map: Mapping[str, Any], name: str, actual: torch.Tensor) -> None:
    _require(name in sd_map, f"Missing shapes_dtypes[{name}]")
    entry = sd_map[name]
    _require(isinstance(entry, Mapping), f"shapes_dtypes[{name}] must be mapping")
    _require("shape" in entry and "dtype" in entry, f"shapes_dtypes[{name}] missing shape/dtype")
    sh = entry["shape"]
    dt = entry["dtype"]
    _require(isinstance(sh, list) and all(type(x) is int and x >= 0 for x in sh), f"Bad shape metadata on {name}: {sh}")
    _require(isinstance(dt, str), f"Bad dtype metadata on {name}: {dt}")
    _require(sh == list(actual.shape) and dt == str(actual.dtype), f"Metadata mismatch on {name}")


class TierACounter:
    def __init__(self) -> None:
        self.pre_diffusion_calls: int = 0
        self.pre_confidence_calls: int = 0

    @property
    def total_calls(self) -> int:
        return self.pre_diffusion_calls + self.pre_confidence_calls

    def to_dict(self) -> Dict[str, int]:
        return {
            "pre_diffusion_tier_a_calls": self.pre_diffusion_calls,
            "pre_confidence_tier_a_calls": self.pre_confidence_calls,
            "total_tier_a_calls": self.total_calls,
        }


class VerifiedTrajectoryHandle:
    """Immutable Tier-B guard holding strong references, object IDs, `_version` snapshots, and Tier-A SHAs."""

    def __init__(
        self,
        *,
        bundle: Mapping[str, Any],
        branch_evidence: BranchEvidence,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        zz: torch.Tensor,
        tier_a_report: Mapping[str, Any],
    ) -> None:
        tens = bundle["tensors"]
        guarded = {
            "s_inputs": s_inputs,
            "s_trunk": s_trunk,
            "zz": zz,
            "logits": tens["logits"],
            "pair_z": tens["pair_z"],
            "p_lm": tens["p_lm"],
            "c_l": tens["c_l"],
        }
        versions: Dict[str, int] = {}
        ids: Dict[str, int] = {}
        shas: Dict[str, str] = {}
        for k, t in guarded.items():
            versions[k] = _assert_normal_version_counter(k, t)
            ids[k] = id(t)
            shas[k] = sha256_tensor(t)

        self._strong_refs: Dict[str, torch.Tensor] = guarded
        self._expected_ids: Dict[str, int] = ids
        self._initial_versions: Dict[str, int] = versions
        self._initial_shas: Dict[str, str] = shas
        self._branch_evidence = branch_evidence
        self._tier_a_report = dict(tier_a_report)
        self._tier_a_verified: bool = True
        self.object_identity_checks_passed: int = 0
        self.version_counter_checks_passed: int = 0
        self.post_trajectory_sha256_recheck_passed: Optional[bool] = None

    @property
    def tensors(self) -> Dict[str, torch.Tensor]:
        return self._strong_refs

    @property
    def branch_evidence(self) -> BranchEvidence:
        return self._branch_evidence

    def assert_step_guard(
        self,
        *,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        pair_z: torch.Tensor,
        p_lm: torch.Tensor,
        c_l: torch.Tensor,
    ) -> None:
        _require(self._tier_a_verified is True, "Tier-B guard invoked without prior Tier-A verification")
        consumed = {"s_inputs": s_inputs, "s_trunk": s_trunk, "pair_z": pair_z, "p_lm": p_lm, "c_l": c_l}
        for k, t in consumed.items():
            ref = self._strong_refs[k]
            _require(t is ref and id(t) == self._expected_ids[k], f"Tier-B object identity / rebinding violation on {k}")
        self.object_identity_checks_passed += 1

        for k, t in consumed.items():
            ver = _assert_normal_version_counter(k, t)
            _require(
                ver == self._initial_versions[k],
                f"Tier-B in-place mutation detected on {k}: version {ver} != initial {self._initial_versions[k]}",
            )
        self.version_counter_checks_passed += 1

    def assert_post_trajectory_hashes(self) -> Dict[str, Any]:
        for k, t in self._strong_refs.items():
            _assert_normal_version_counter(k, t)
            cur_sha = sha256_tensor(t)
            _require(
                cur_sha == self._initial_shas[k],
                f"Post-trajectory SHA-256 recheck failed on {k}: {cur_sha} != {self._initial_shas[k]}",
            )
        self.post_trajectory_sha256_recheck_passed = True
        return {
            "tier_a_verified": self._tier_a_verified,
            "tier_b_object_identity_checks_passed": self.object_identity_checks_passed,
            "tier_b_version_counter_checks_passed": self.version_counter_checks_passed,
            "post_trajectory_sha256_recheck_passed": self.post_trajectory_sha256_recheck_passed,
        }


def verify_strict_conditioning_bundle_v3(
    bundle: Mapping[str, Any],
    *,
    branch_evidence: BranchEvidence,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    live_s_inputs: torch.Tensor,
    live_s_trunk: torch.Tensor,
    live_zz: torch.Tensor,
    expected_target_key: str,
    expected_msa_tape_sha: str,
    expected_model_params_sha: str,
    expected_code_version_sha: str,
    expected_noise_schedule_sha: str,
    tier_a_counter: Optional[TierACounter] = None,
    purpose: str = "diffusion",
) -> VerifiedTrajectoryHandle:
    _require(isinstance(bundle, Mapping) and bundle.get("schema") == BUNDLE_SCHEMA_V3, "Invalid or missing v3 bundle schema")
    _require(isinstance(branch_evidence, BranchEvidence), "External BranchEvidence is required")
    prov = bundle.get("provenance")
    tens = bundle.get("tensors")
    _require(isinstance(prov, Mapping) and isinstance(tens, Mapping), "Missing provenance/tensors block")

    req_prov = (
        "arm_id", "intervention_site", "packet_id",
        "target_key", "msa_tape_sha", "model_params_sha", "code_version_sha", "noise_schedule_sha",
        "relp_sha", "atom_ref_feats_sha",
        "s_inputs_sha", "s_trunk_sha", "source_z_sha",
        "logits_sha", "pair_z_sha", "p_lm_sha", "c_l_sha",
        "shapes_dtypes",
    )
    for k in req_prov:
        _require(k in prov and prov[k] is not None, f"Missing required provenance field: {k}")

    _require(prov["arm_id"] == branch_evidence.arm_id, f"arm_id mismatch: {prov['arm_id']} != {branch_evidence.arm_id}")
    _require(prov["intervention_site"] == branch_evidence.intervention_site, "intervention_site mismatch")
    _require(prov["packet_id"] == branch_evidence.packet_id, "packet_id mismatch")
    _require(prov["target_key"] == expected_target_key, "target_key mismatch")
    _require(prov["msa_tape_sha"] == expected_msa_tape_sha, "msa_tape_sha mismatch")
    _require(prov["model_params_sha"] == expected_model_params_sha, "model_params_sha mismatch")
    _require(prov["code_version_sha"] == expected_code_version_sha, "code_version_sha mismatch")
    _require(prov["noise_schedule_sha"] == expected_noise_schedule_sha, "noise_schedule_sha mismatch")
    _require(prov["relp_sha"] == hash_relp_feature(feat["relp"]), "relp_sha mismatch")
    _require(prov["atom_ref_feats_sha"] == hash_atom_ref_features(feat), "atom_ref_feats_sha mismatch")

    for nm, live_t, ev_sha, prov_k in (
        ("s_inputs", live_s_inputs, branch_evidence.expected_s_inputs_sha, "s_inputs_sha"),
        ("s_trunk", live_s_trunk, branch_evidence.expected_s_trunk_sha, "s_trunk_sha"),
        ("zz", live_zz, branch_evidence.expected_source_z_sha, "source_z_sha"),
    ):
        _assert_normal_version_counter(nm, live_t)
        _require(_finite_ok(live_t), f"Non-finite live {nm}")
        live_sha = sha256_tensor(live_t)
        _require(live_sha == ev_sha, f"Live {nm} disagrees with external BranchEvidence ({live_sha} != {ev_sha})")
        _require(prov[prov_k] == ev_sha, f"Bundle {prov_k} disagrees with external BranchEvidence ({prov[prov_k]} != {ev_sha})")

    if branch_evidence.intervention_site == "M2_pre_cyc9":
        _require(prov.get("s_cur_cyc9_sha") == branch_evidence.expected_s_cur_cyc9_sha, "M2 bundle s_cur_cyc9_sha mismatch")
        _require(prov.get("z_post_edited_sha") == branch_evidence.expected_z_post_edited_sha, "M2 bundle z_post_edited_sha mismatch")

    sd_map = prov["shapes_dtypes"]
    _require(isinstance(sd_map, Mapping) and frozenset(sd_map.keys()) == REQUIRED_SD_KEYS, f"Unexpected shapes_dtypes keys")
    _check_shape_dtype_entry(sd_map, "s_inputs", live_s_inputs)
    _check_shape_dtype_entry(sd_map, "s_trunk", live_s_trunk)
    _check_shape_dtype_entry(sd_map, "zz", live_zz)

    for tname in ("logits", "pair_z", "p_lm", "c_l"):
        t = tens.get(tname)
        _assert_normal_version_counter(tname, t)
        _require(_finite_ok(t), f"Non-finite payload tensor {tname}")
        _check_shape_dtype_entry(sd_map, tname, t)
        _require(sha256_tensor(t) == prov[f"{tname}_sha"], f"Payload SHA mismatch on {tname}")

    with torch.no_grad():
        exp_logits = distogram_head(live_zz)
        exp_pair_z = diffusion_module.diffusion_conditioning.prepare_cache(feat["relp"], live_zz, False)
        req_keys = ATOM_REF_KEYS + ("pad_info",)
        exp_p_lm, exp_c_l = diffusion_module.atom_attention_encoder.prepare_cache(
            **{k: feat[k] for k in req_keys}, r_l=True, z=exp_pair_z, inplace_safe=False
        )
    for tname, exp_t in (("logits", exp_logits), ("pair_z", exp_pair_z), ("p_lm", exp_p_lm), ("c_l", exp_c_l)):
        act_t = tens[tname]
        _require(act_t.shape == exp_t.shape and act_t.dtype == exp_t.dtype, f"Recompute shape/dtype mismatch on {tname}")
        max_d = float((act_t - exp_t).abs().max().item())
        _require(max_d == 0.0, f"Independent two-layer recompute mismatch on {tname}: max_abs_diff={max_d}")

    if tier_a_counter is not None:
        if purpose == "diffusion":
            tier_a_counter.pre_diffusion_calls += 1
        elif purpose == "confidence":
            tier_a_counter.pre_confidence_calls += 1
        else:
            raise ValueError(f"Unknown Tier-A purpose: {purpose}")

    report = {
        "verified": True,
        "purpose": purpose,
        "arm_id": branch_evidence.arm_id,
        "packet_id": branch_evidence.packet_id,
        "source_z_sha": branch_evidence.expected_source_z_sha,
        "s_trunk_sha": branch_evidence.expected_s_trunk_sha,
    }
    return VerifiedTrajectoryHandle(
        bundle=bundle, branch_evidence=branch_evidence,
        s_inputs=live_s_inputs, s_trunk=live_s_trunk, zz=live_zz, tier_a_report=report,
    )


# ---------------------------------------------------------------------------
# 4. Verified Consumers: Strict Schedule/Tape Binding & Strict 6-Field Confidence (§109 #1 & #2!)
# ---------------------------------------------------------------------------


def verify_live_diffusion_tape(
    tape: Mapping[str, torch.Tensor],
    *,
    n_steps: int,
    expected_n_atoms: int,
    expected_noise_schedule_sha: str,
    expected_tape4_sha: str,
) -> Dict[str, Any]:
    """Verify LIVE `tape['schedule']` and all 4 noise tensors BEFORE denoiser call #0 (§109 #1)."""
    _require(isinstance(tape, Mapping), "tape must be a mapping")
    _require("schedule" in tape and isinstance(tape["schedule"], torch.Tensor), "Missing live tape['schedule']")
    sched = tape["schedule"]
    _assert_normal_version_counter("tape.schedule", sched)
    _require(sched.ndim == 1 and int(sched.shape[0]) == int(n_steps) + 1, f"Bad live schedule shape: {tuple(sched.shape)}")
    _require(sched.dtype == torch.float32, f"Bad live schedule dtype: {sched.dtype}")
    _require(_finite_ok(sched), "Non-finite live tape['schedule']")
    _require(float(sched[-1].item()) == 0.0, f"Live schedule terminal value != 0.0: {float(sched[-1].item())}")
    actual_sched_sha = sha256_tensor(sched)
    _require(
        actual_sched_sha == expected_noise_schedule_sha,
        f"Live tape['schedule'] SHA mismatch BEFORE step 0: actual {actual_sched_sha} != expected {expected_noise_schedule_sha}",
    )

    for k in NOISE_TAPE_4KEYS:
        _require(k in tape and isinstance(tape[k], torch.Tensor), f"Missing live tape['{k}']")
        tk = tape[k]
        _assert_normal_version_counter(f"tape.{k}", tk)
        _require(tk.dtype == torch.float32, f"Bad live tape['{k}'] dtype: {tk.dtype}")
        _require(_finite_ok(tk), f"Non-finite live tape['{k}']")

    eps0 = tape["eps0"]
    _require(eps0.ndim == 3 and int(eps0.shape[1]) == int(expected_n_atoms) and int(eps0.shape[2]) == 3,
             f"Bad eps0 shape: {tuple(eps0.shape)}")
    batch = int(eps0.shape[0])
    _require(batch >= 1, "Empty diffusion batch")
    _require(tuple(tape["rotation"].shape) == (n_steps, batch, 3, 3), f"Bad rotation shape: {tuple(tape['rotation'].shape)}")
    _require(tuple(tape["translation"].shape) == (n_steps, batch, 1, 3), f"Bad translation shape: {tuple(tape['translation'].shape)}")
    _require(tuple(tape["eps"].shape) == (n_steps, batch, expected_n_atoms, 3), f"Bad eps shape: {tuple(tape['eps'].shape)}")

    actual_tape4_sha = sha256_tape4_compat(tape)
    _require(
        actual_tape4_sha == expected_tape4_sha,
        f"Live 4-tensor noise tape SHA mismatch BEFORE step 0: actual {actual_tape4_sha} != expected {expected_tape4_sha}",
    )
    return {
        "live_schedule_verified": True,
        "live_schedule_sha256": actual_sched_sha,
        "live_tape4_verified": True,
        "live_tape4_sha256": actual_tape4_sha,
        "batch": batch,
    }


def _stock_step(x: torch.Tensor, x0_hat: torch.Tensor, t_hat: torch.Tensor, t_next: torch.Tensor, eta: float = 1.5) -> torch.Tensor:
    return x + eta * (t_next - t_hat) * ((x - x0_hat) / t_hat)


@torch.no_grad()
def run_verified_denoiser_step(
    *,
    handle: VerifiedTrajectoryHandle,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    x_noisy: torch.Tensor,
    t_hat: torch.Tensor,
    step_counter: Optional[List[int]] = None,
) -> torch.Tensor:
    _require(isinstance(handle, VerifiedTrajectoryHandle), "Valid VerifiedTrajectoryHandle required before denoiser call")
    tmap = handle.tensors
    handle.assert_step_guard(
        s_inputs=tmap["s_inputs"], s_trunk=tmap["s_trunk"],
        pair_z=tmap["pair_z"], p_lm=tmap["p_lm"], c_l=tmap["c_l"],
    )
    if step_counter is not None:
        step_counter[0] += 1
    out = diffusion_module(
        x_noisy=x_noisy,
        t_hat_noise_level=t_hat,
        input_feature_dict=feat,
        s_inputs=tmap["s_inputs"],
        s_trunk=tmap["s_trunk"],
        z_trunk=None,
        pair_z=tmap["pair_z"],
        p_lm=tmap["p_lm"],
        c_l=tmap["c_l"],
        chunk_size=None,
        inplace_safe=False,
        enable_efficient_fusion=False,
    )
    _require(_finite_ok(out), "Non-finite denoiser output")
    return out


@torch.no_grad()
def run_verified_clean_diffusion(
    *,
    bundle: Mapping[str, Any],
    branch_evidence: BranchEvidence,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    live_s_inputs: torch.Tensor,
    live_s_trunk: torch.Tensor,
    live_zz: torch.Tensor,
    tape: Mapping[str, torch.Tensor],
    expected_target_key: str,
    expected_msa_tape_sha: str,
    expected_model_params_sha: str,
    expected_code_version_sha: str,
    expected_noise_schedule_sha: str,
    expected_tape4_sha: str,
    tier_a_counter: TierACounter,
    n_steps: int = 200,
    mid_step_hook: Optional[Callable[[int, VerifiedTrajectoryHandle], None]] = None,
    denoiser_call_counter: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run unmodified diffusion (ZERO VJP) with live tape+schedule verification & Tier-A BEFORE denoiser step 0."""
    # 1. Verify LIVE schedule & 4 noise tensors BEFORE Tier A or denoiser call #0!
    n_atoms_expected = int(feat["atom_to_token_idx"].numel())
    tape_audit = verify_live_diffusion_tape(
        tape,
        n_steps=n_steps,
        expected_n_atoms=n_atoms_expected,
        expected_noise_schedule_sha=expected_noise_schedule_sha,
        expected_tape4_sha=expected_tape4_sha,
    )
    # 2. Tier-A bundle & external BranchEvidence verification BEFORE denoiser call #0!
    handle = verify_strict_conditioning_bundle_v3(
        bundle,
        branch_evidence=branch_evidence,
        distogram_head=distogram_head,
        diffusion_module=diffusion_module,
        feat=feat,
        live_s_inputs=live_s_inputs,
        live_s_trunk=live_s_trunk,
        live_zz=live_zz,
        expected_target_key=expected_target_key,
        expected_msa_tape_sha=expected_msa_tape_sha,
        expected_model_params_sha=expected_model_params_sha,
        expected_code_version_sha=expected_code_version_sha,
        expected_noise_schedule_sha=expected_noise_schedule_sha,
        tier_a_counter=tier_a_counter,
        purpose="diffusion",
    )

    noise = tape["schedule"]
    x = (tape["eps0"] * noise[0]).clone().to(torch.float32)
    batch = int(x.shape[0])
    v_noise = noise.tolist()

    if x.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i in range(int(n_steps)):
        if mid_step_hook is not None:
            mid_step_hook(i, handle)
        R_mat = tape["rotation"][i]
        t_vec = tape["translation"][i]
        c_vec = x.mean(dim=-2, keepdim=True)
        x = torch.einsum("bij,bnj->bni", R_mat, x - c_vec) + t_vec

        prev, nxt = noise[i], noise[i + 1]
        th = prev * (1.8 if v_noise[i + 1] > 1.0 else 1.0)
        x = x + 1.003 * (th.square() - prev.square()).clamp_min(0.0).sqrt() * tape["eps"][i]
        level = th.expand(batch)

        b = run_verified_denoiser_step(
            handle=handle,
            diffusion_module=diffusion_module,
            feat=feat,
            x_noisy=x,
            t_hat=level,
            step_counter=denoiser_call_counter,
        )
        x = _stock_step(x, b, th, nxt)

    if x.device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    audit = handle.assert_post_trajectory_hashes()
    # Re-verify live schedule & tape post-trajectory as well
    post_tape_audit = verify_live_diffusion_tape(
        tape,
        n_steps=n_steps,
        expected_n_atoms=n_atoms_expected,
        expected_noise_schedule_sha=expected_noise_schedule_sha,
        expected_tape4_sha=expected_tape4_sha,
    )
    audit["live_schedule_pre_and_post_verified"] = bool(tape_audit["live_schedule_verified"] and post_tape_audit["live_schedule_verified"])
    audit["live_tape4_pre_and_post_verified"] = bool(tape_audit["live_tape4_verified"] and post_tape_audit["live_tape4_verified"])
    _require(audit["tier_b_object_identity_checks_passed"] == int(n_steps), "Incomplete Tier-B identity check count")
    _require(audit["tier_b_version_counter_checks_passed"] == int(n_steps), "Incomplete Tier-B version check count")
    _require(audit["post_trajectory_sha256_recheck_passed"] is True, "Post-trajectory SHA recheck failed")
    _require(_finite_ok(x), "Non-finite final diffusion coordinates")

    return {
        "x_raw": x.detach().cpu().clone(),
        "wall_s": float(wall_s),
        "guard_audit": audit,
    }


def validate_and_extract_confidence_summary(
    sc_list: Sequence[Mapping[str, Any]],
    *,
    expected_batch: int,
) -> List[Dict[str, float]]:
    """Strict `S x 6` finite validation of confidence summaries (§109 #2: NEVER skips missing keys or NaNs!)."""
    _require(isinstance(sc_list, Sequence), f"Confidence summary must be sequence, got {type(sc_list).__name__}")
    _require(len(sc_list) == int(expected_batch), f"Confidence summary length {len(sc_list)} != expected batch {expected_batch}")
    out: List[Dict[str, float]] = []
    for si, sc in enumerate(sc_list):
        _require(isinstance(sc, Mapping), f"Confidence summary sample {si} is not a mapping")
        row: Dict[str, float] = {}
        for k in REQUIRED_CONF_KEYS:
            _require(k in sc, f"Confidence summary sample {si} missing required field {k!r}")
            raw_v = sc[k]
            val = float(raw_v.item()) if isinstance(raw_v, torch.Tensor) else float(raw_v)
            _require(math.isfinite(val), f"Confidence summary sample {si} field {k!r} is non-finite: {val}")
            row[k] = val
        out.append(row)
    return out


def compare_full_confidence_tuples(
    conf_a: Mapping[str, Any],
    conf_b: Mapping[str, Any],
    *,
    tol: float = 1e-6,
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    """Compare ALL `S x 6` required fields between two confidence scoring outputs (§109 #2)."""
    sa = conf_a["per_sample"]
    sb = conf_b["per_sample"]
    _require(len(sa) == len(sb) and len(sa) > 0, f"Confidence sample count mismatch: {len(sa)} vs {len(sb)}")
    per_field_max: Dict[str, float] = {k: 0.0 for k in REQUIRED_CONF_KEYS}
    overall_max = 0.0
    for si, (ra, rb) in enumerate(zip(sa, sb)):
        for k in REQUIRED_CONF_KEYS:
            _require(k in ra and k in rb, f"Missing field {k!r} in sample {si} comparison")
            va, vb = float(ra[k]), float(rb[k])
            _require(math.isfinite(va) and math.isfinite(vb), f"Non-finite field {k!r} in sample {si}")
            d = abs(va - vb)
            if d > per_field_max[k]:
                per_field_max[k] = d
            if d > overall_max:
                overall_max = d
    ok = bool(overall_max <= float(tol))
    if raise_on_fail:
        _require(ok, f"Full 6-field confidence mismatch exceeded tol={tol}: {per_field_max}")
    return {
        "n_samples_compared": len(sa),
        "n_fields_per_sample": len(REQUIRED_CONF_KEYS),
        "per_field_max_abs_diff": per_field_max,
        "overall_max_abs_diff": overall_max,
        "tol": float(tol),
        "passed": ok,
    }


@torch.no_grad()
def run_verified_confidence_scoring(
    *,
    bundle: Mapping[str, Any],
    branch_evidence: BranchEvidence,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    confidence_fn: Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]],
    configs: Any,
    feat: Mapping[str, Any],
    live_s_inputs: torch.Tensor,
    live_s_trunk: torch.Tensor,
    live_zz: torch.Tensor,
    x_pred_coords: torch.Tensor,
    expected_target_key: str,
    expected_msa_tape_sha: str,
    expected_model_params_sha: str,
    expected_code_version_sha: str,
    expected_noise_schedule_sha: str,
    tier_a_counter: TierACounter,
    pair_mask: Optional[torch.Tensor] = None,
    chunk_size: Optional[int] = None,
    triangle_kwargs: Optional[Dict[str, Any]] = None,
    summary_fn: Optional[Callable[..., Tuple[List[Dict[str, Any]], Any]]] = None,
) -> Dict[str, Any]:
    """Tier-A verified ConfidenceHead + strict `S x 6` finite confidence summary."""
    handle = verify_strict_conditioning_bundle_v3(
        bundle,
        branch_evidence=branch_evidence,
        distogram_head=distogram_head,
        diffusion_module=diffusion_module,
        feat=feat,
        live_s_inputs=live_s_inputs,
        live_s_trunk=live_s_trunk,
        live_zz=live_zz,
        expected_target_key=expected_target_key,
        expected_msa_tape_sha=expected_msa_tape_sha,
        expected_model_params_sha=expected_model_params_sha,
        expected_code_version_sha=expected_code_version_sha,
        expected_noise_schedule_sha=expected_noise_schedule_sha,
        tier_a_counter=tier_a_counter,
        purpose="confidence",
    )
    tmap = handle.tensors
    device = tmap["zz"].device
    y_dev = x_pred_coords.to(device=device, dtype=torch.float32)
    _require(y_dev.ndim == 3 and _finite_ok(y_dev), "Invalid or non-finite coordinates passed to confidence scoring")
    expected_batch = int(y_dev.shape[0])

    contact_probs = sample_confidence.compute_contact_prob(
        distogram_logits=tmap["logits"], **sample_confidence.get_bin_params(configs.loss.distogram)
    )
    extra_kw = dict(triangle_kwargs) if triangle_kwargs else {}
    plddt_l, pae_l, pde_l, _ = confidence_fn(
        input_feature_dict=feat,
        s_inputs=tmap["s_inputs"],
        s_trunk=tmap["s_trunk"],
        z_trunk=tmap["zz"],
        pair_mask=pair_mask,
        x_pred_coords=y_dev,
        inplace_safe=False,
        chunk_size=chunk_size,
        **extra_kw,
    )
    _require(_finite_ok(contact_probs, plddt_l, pae_l, pde_l), "Non-finite confidence head logits or contact_probs")
    sfn = summary_fn if summary_fn is not None else sample_confidence.compute_full_data_and_summary
    sc_list, _ = sfn(
        configs=configs,
        pae_logits=pae_l,
        plddt_logits=plddt_l,
        pde_logits=pde_l,
        contact_probs=contact_probs,
        token_asym_id=feat["asym_id"],
        token_has_frame=feat["has_frame"],
        atom_coordinate=y_dev,
        atom_to_token_idx=feat["atom_to_token_idx"],
        atom_is_polymer=1 - feat["is_ligand"],
        N_recycle=10,
        interested_atom_mask=None,
        return_full_data=False,
        mol_id=None,
        elements_one_hot=None,
    )
    per_sample = validate_and_extract_confidence_summary(sc_list, expected_batch=expected_batch)
    audit = handle.assert_post_trajectory_hashes()
    return {
        "arm_trunk_source": {
            "arm_id": branch_evidence.arm_id,
            "intervention_site": branch_evidence.intervention_site,
            "packet_id": branch_evidence.packet_id,
            "s_inputs_sha": branch_evidence.expected_s_inputs_sha,
            "s_trunk_sha": branch_evidence.expected_s_trunk_sha,
            "source_z_sha": branch_evidence.expected_source_z_sha,
            "logits_sha": bundle["provenance"]["logits_sha"],
        },
        "per_sample": per_sample,
        "ranking_scores": [s["ranking_score"] for s in per_sample],
        "all_6_fields_finite": True,
        "n_samples_verified": expected_batch,
        "post_score_sha256_recheck_passed": audit["post_trajectory_sha256_recheck_passed"],
    }


def select_primary_and_diagnostic_indices(
    *,
    fixed_base_top1_idx: int,
    primary_source_tag: str,
    base_trunk_scores: Sequence[float],
    arm_trunk_scores: Sequence[float],
    huber_losses: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    _require(primary_source_tag == "base_u_fixed_top1", f"Primary selector must be 'base_u_fixed_top1', got {primary_source_tag!r}")
    n = len(base_trunk_scores)
    _require(n > 0 and len(arm_trunk_scores) == n, "Score length mismatch")
    _require(all(math.isfinite(float(x)) for x in base_trunk_scores), "Non-finite base_trunk_scores")
    _require(all(math.isfinite(float(x)) for x in arm_trunk_scores), "Non-finite arm_trunk_scores")
    _require(0 <= int(fixed_base_top1_idx) < n, f"fixed_base_top1_idx {fixed_base_top1_idx} out of range")
    base_top1 = int(max(range(n), key=lambda i: (float(base_trunk_scores[i]), -i)))
    arm_top1 = int(max(range(n), key=lambda i: (float(arm_trunk_scores[i]), -i)))
    huber_top1 = None
    if huber_losses is not None:
        _require(len(huber_losses) == n, "huber_losses length mismatch")
        _require(all(math.isfinite(float(x)) for x in huber_losses), "Non-finite huber_losses")
        huber_top1 = int(min(range(n), key=lambda i: (float(huber_losses[i]), i)))
    return {
        "primary_source_tag": primary_source_tag,
        "primary_selected_idx": int(fixed_base_top1_idx),
        "diagnostic_base_trunk_top1_idx": base_top1,
        "diagnostic_arm_trunk_top1_idx": arm_top1,
        "diagnostic_huber_top1_idx": huber_top1,
        "arm_flipped_rank_vs_primary": bool(arm_top1 != int(fixed_base_top1_idx)),
        "primary_was_overwritten_by_steered": False,
    }


# ---------------------------------------------------------------------------
# 5. Geometry Metrics: Proper-Rotation Kabsch & Strict <1.5 A Close Contacts
# ---------------------------------------------------------------------------


def kabsch_rmsd_proper_f64(p_coords: np.ndarray, q_coords: np.ndarray) -> float:
    P = np.asarray(p_coords, dtype=np.float64)
    Q = np.asarray(q_coords, dtype=np.float64)
    _require(P.ndim == 2 and Q.ndim == 2 and P.shape == Q.shape and P.shape[1] == 3 and P.shape[0] >= 1,
             f"Invalid Kabsch input shapes: {P.shape} vs {Q.shape}")
    _require(bool(np.isfinite(P).all()) and bool(np.isfinite(Q).all()), "Non-finite coords in Kabsch")
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    if float(np.linalg.det(Vt.T @ U.T)) < 0.0:
        Vt[-1, :] *= -1.0
    R = Vt.T @ U.T
    _require(abs(float(np.linalg.det(R)) - 1.0) <= 1e-9, f"Kabsch det(R) != +1: {np.linalg.det(R)}")
    _require(float(np.max(np.abs(R.T @ R - np.eye(3)))) <= 1e-9, "Kabsch R not orthogonal")
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=-1))))


def build_chain_backbone_atom_indices(
    *,
    asym_a: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    atom_names: Sequence[str],
) -> Dict[int, Dict[str, Any]]:
    chains: Dict[int, Dict[str, Any]] = {}
    for cid in sorted(set(int(x) for x in asym_a.tolist())):
        cmask = asym_a == cid
        c_p = bool(is_p[cmask].any())
        c_r = bool(is_r[cmask].any())
        if c_p and not c_r:
            target_atom, ctype = "CA", "protein"
        elif c_r and not c_p:
            target_atom, ctype = "C1'", "rna"
        else:
            raise ValueError(f"Chain asym_id={cid} is neither pure protein nor pure RNA")
        idxs = [i for i in np.where(cmask)[0].tolist() if str(atom_names[i]) == target_atom]
        _require(len(idxs) > 0, f"Chain asym_id={cid} ({ctype}) has 0 '{target_atom}' backbone atoms")
        chains[cid] = {"chain_type": ctype, "backbone_atom": target_atom, "atom_indices": np.asarray(idxs, dtype=np.int64)}
    _require(len(chains) > 0, "No polymer chains found")
    return chains


def compute_per_chain_internal_rmsd(
    x_arm_np: np.ndarray,
    x_base_np: np.ndarray,
    chain_bb_map: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    per_chain: Dict[str, float] = {}
    vals: List[float] = []
    for cid in sorted(chain_bb_map.keys()):
        idxs = chain_bb_map[cid]["atom_indices"]
        r = kabsch_rmsd_proper_f64(x_arm_np[idxs], x_base_np[idxs])
        per_chain[str(cid)] = r
        vals.append(r)
    return {"per_chain_rmsd": per_chain, "chain_mean_rmsd": float(np.mean(vals)), "chain_max_rmsd": float(np.max(vals))}


def cross_type_pr_pair_set(
    xyz_np: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    cutoff: float = CLOSE_CONTACT_CUTOFF_A,
) -> set:
    p_idx = np.where(is_p)[0]
    r_idx = np.where(is_r)[0]
    if len(p_idx) == 0 or len(r_idx) == 0:
        return set()
    tp = cKDTree(xyz_np[p_idx])
    tr = cKDTree(xyz_np[r_idx])
    nbrs = tp.query_ball_tree(tr, r=float(cutoff))
    out = set()
    cut_f = float(cutoff)
    for k, lst in enumerate(nbrs):
        if not lst:
            continue
        pa = int(p_idx[k])
        p_xyz = xyz_np[pa]
        for m in lst:
            ra = int(r_idx[m])
            if float(np.linalg.norm(p_xyz - xyz_np[ra])) < cut_f:
                out.add((min(pa, ra), max(pa, ra)))
    return out


def compute_close_contact_diffs(
    *,
    x_arm_np: np.ndarray,
    base_sn_set: set,
    base_pr_set: set,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    atom_names: Sequence[str],
    cutoff: float = CLOSE_CONTACT_CUTOFF_A,
) -> Dict[str, int]:
    sn_set = same_type_nonlocal_pair_set(x_arm_np, is_p, is_r, asym_a, res_a, atom_names=list(atom_names), cutoff=cutoff)
    pr_set = cross_type_pr_pair_set(x_arm_np, is_p, is_r, cutoff=cutoff)
    return {
        "total_sn": len(sn_set),
        "added_sn": len(sn_set - base_sn_set),
        "removed_sn": len(base_sn_set - sn_set),
        "pr_lt15_total": len(pr_set),
        "pr_lt15_added": len(pr_set - base_pr_set),
        "pr_lt15_removed": len(base_pr_set - pr_set),
    }


# ---------------------------------------------------------------------------
# 6. Dynamic R3 Aggregation, 20-Slot Gates & Disk Re-Aggregation (§109 #2 & #4!)
# ---------------------------------------------------------------------------


def _verify_parity_v2_2_record(
    p_info: Any,
    expected_ctx: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Independently verify a persisted v2.2 parity summary from raw numerical fields (no blind boolean trust)."""
    if not isinstance(p_info, Mapping):
        return False
    if p_info.get("parity_schema") != "active_vs_full_parity_v2_2":
        return False
    for bk in (
        "passed", "floored_norm_bound_passed", "abs_cap_bound_passed",
        "local_spacing_bound_passed", "proxy_prob_bound_passed",
        "input_dtypes_all_fp32", "input_fp32_exact_equal",
        "dz_exact_symmetric", "dz_outside_active_mask_exact_zero",
    ):
        if p_info.get(bk) is not True:
            return False
    ctx = p_info.get("context")
    if not isinstance(ctx, Mapping):
        return False
    for ck in ("packet_id", "arm_id", "site", "is_r2_repeat"):
        if ck not in ctx:
            return False
    if expected_ctx is not None:
        for ck, cv in expected_ctx.items():
            if ctx.get(ck) != cv:
                return False
    res_names = ("act_minus_ref", "full_minus_ref", "act_minus_full")
    for dk in ("max_abs_err", "max_floored_norm_err", "max_local_ratio", "max_proxy_prob_err", "max_centered_err"):
        d = p_info.get(dk)
        if not isinstance(d, Mapping):
            return False
        for rn in res_names:
            val = d.get(rn)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
                return False
    for rn in res_names:
        if float(p_info["max_floored_norm_err"][rn]) > PARITY_V2_2_FLOORED_NORM_TOL:
            return False
        if float(p_info["max_abs_err"][rn]) > PARITY_V2_2_ABS_CAP_TOL:
            return False
        if float(p_info["max_local_ratio"][rn]) > 1.0:
            return False
        if float(p_info["max_proxy_prob_err"][rn]) > PARITY_V2_2_PROXY_PROB_TOL:
            return False
    w_loc = p_info.get("worst_local_ratio_location")
    if not isinstance(w_loc, Mapping):
        return False
    for rn in res_names:
        rec = w_loc.get(rn)
        if not isinstance(rec, Mapping):
            return False
        ref_v = rec.get("ref_val")
        abs_e = rec.get("abs_err")
        if (
            not isinstance(ref_v, (int, float)) or isinstance(ref_v, bool) or not math.isfinite(float(ref_v))
            or not isinstance(abs_e, (int, float)) or isinstance(abs_e, bool) or not math.isfinite(float(abs_e))
        ):
            return False
        h_recomp = floored_fp32_spacing(float(ref_v))
        ll_recomp = max(PARITY_V2_2_LOCAL_FLOOR_TOL, PARITY_V2_2_LOCAL_SPACING_MULT * h_recomp)
        if float(abs_e) > ll_recomp:
            return False
    return True


def compute_r3_audit(
    *,
    expected_n_steps: int,
    expected_n_packets: int,
    tier_a_counter_dict: Mapping[str, int],
    base_guard_audit: Mapping[str, Any],
    base_dual_conf_audit: Mapping[str, Any],
    base_conf1: Mapping[str, Any],
    base_conf2: Mapping[str, Any],
    r2_guard_audit: Mapping[str, Any],
    r2_conf_base: Mapping[str, Any],
    r2_conf_arm: Mapping[str, Any],
    r2_parity_v2_2: Mapping[str, Any],
    r2_first_parity_v2_2: Optional[Mapping[str, Any]],
    packet_logs: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Dynamically aggregate Gate R3 from auditable per-run evidence (independently verifying parity numerics!)."""
    exp_diff = 1 + 1 + expected_n_packets * len(STAGE1B_ARMS)
    exp_conf = 2 * exp_diff
    exp_tier_a = exp_diff + exp_conf

    def _guard_ok(ga: Mapping[str, Any]) -> bool:
        return (
            ga.get("tier_a_verified") is True
            and ga.get("tier_b_object_identity_checks_passed") == expected_n_steps
            and ga.get("tier_b_version_counter_checks_passed") == expected_n_steps
            and ga.get("post_trajectory_sha256_recheck_passed") is True
            and ga.get("live_schedule_pre_and_post_verified") is True
            and ga.get("live_tape4_pre_and_post_verified") is True
        )

    def _conf_ok(cf: Mapping[str, Any]) -> bool:
        return cf.get("all_6_fields_finite") is True and cf.get("post_score_sha256_recheck_passed") is True

    n_guards_ok = int(_guard_ok(base_guard_audit)) + int(_guard_ok(r2_guard_audit))
    n_confs_ok = int(_conf_ok(base_conf1)) + int(_conf_ok(base_conf2)) + int(_conf_ok(r2_conf_base)) + int(_conf_ok(r2_conf_arm))
    n_c_l_zero = 0
    n_cancel_expected = 0
    n_cancel_ok = 0
    n_parity_expected = 0
    n_parity_ok = 0

    for pid in sorted(packet_logs.keys()):
        arms = packet_logs[pid]["arms"]
        for arm_id in STAGE1B_ARMS:
            a = arms[arm_id]
            n_guards_ok += int(_guard_ok(a["guard_audit"]))
            n_confs_ok += int(_conf_ok(a["conf_base_trunk"])) + int(_conf_ok(a["conf_arm_trunk"]))
            if a["l2_conditioning_diffs_vs_base"]["c_l"]["max_abs_diff"] == 0.0:
                n_c_l_zero += 1
            if arm_id in ("M1_Null192", "M1_Antisym", "M2_PreCyc9_Null192"):
                n_cancel_expected += 1
                if a["l1_opt_and_injection"].get("entry_cancel_passed") is True:
                    n_cancel_ok += 1
            if arm_id in ("M1_Row63", "M2_PreCyc9_Row63"):
                n_parity_expected += 1
                exp_site = "M1_post_trunk" if arm_id == "M1_Row63" else "M2_pre_cyc9"
                p_info = a["l1_opt_and_injection"].get("active_vs_full_parity_v2_2")
                if _verify_parity_v2_2_record(
                    p_info,
                    expected_ctx={"packet_id": pid, "arm_id": arm_id, "site": exp_site, "is_r2_repeat": False},
                ):
                    n_parity_ok += 1

    r2_repeat_parity_ok = _verify_parity_v2_2_record(
        r2_parity_v2_2,
        expected_ctx={"packet_id": R2_REPEAT_OID, "arm_id": "M1_Row63", "site": "M1_post_trunk", "is_r2_repeat": True},
    )
    r2_first_copy_ok = False
    if r2_first_parity_v2_2 is not None and R2_REPEAT_OID in packet_logs:
        src_p = packet_logs[R2_REPEAT_OID]["arms"]["M1_Row63"]["l1_opt_and_injection"].get("active_vs_full_parity_v2_2")
        r2_first_copy_ok = bool(
            _verify_parity_v2_2_record(
                r2_first_parity_v2_2,
                expected_ctx={"packet_id": R2_REPEAT_OID, "arm_id": "M1_Row63", "site": "M1_post_trunk", "is_r2_repeat": False},
            )
            and r2_first_parity_v2_2 == src_p
        )

    checks = {
        "tier_a_counts_exact": bool(
            tier_a_counter_dict.get("pre_diffusion_tier_a_calls") == exp_diff
            and tier_a_counter_dict.get("pre_confidence_tier_a_calls") == exp_conf
            and tier_a_counter_dict.get("total_tier_a_calls") == exp_tier_a
        ),
        "all_trajectory_guards_and_live_tapes_passed": bool(n_guards_ok == exp_diff),
        "all_confidence_6field_finite_and_post_sha_passed": bool(n_confs_ok == exp_conf),
        "base_dual_conf_6field_consistent": bool(base_dual_conf_audit.get("passed") is True),
        "all_steered_arms_c_l_exact_zero_diff": bool(n_c_l_zero == expected_n_packets * len(STAGE1B_ARMS)),
        "all_entry_cancel_controls_passed": bool(n_cancel_ok == n_cancel_expected and n_cancel_expected == 3 * expected_n_packets),
        "all_row63_active_vs_full_parity_v2_2_passed": bool(n_parity_ok == n_parity_expected and n_parity_expected == 2 * expected_n_packets),
        "r2_repeat_active_vs_full_parity_v2_2_passed": bool(r2_repeat_parity_ok),
        "r2_first_run_parity_matches_pkt01_m1_row63": bool(r2_first_copy_ok),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "trajectories_verified": n_guards_ok,
            "trajectories_expected": exp_diff,
            "confidence_calls_verified": n_confs_ok,
            "confidence_calls_expected": exp_conf,
            "c_l_zero_arms": n_c_l_zero,
            "entry_cancel_controls_passed": n_cancel_ok,
            "entry_cancel_controls_expected": n_cancel_expected,
            "row63_parity_v2_2_passed": n_parity_ok,
            "row63_parity_v2_2_expected": n_parity_expected,
            "r2_repeat_parity_v2_2_passed": int(r2_repeat_parity_ok),
            "r2_repeat_parity_v2_2_expected": 1,
        },
    }


def _validate_arm_slots(
    arm_name: str,
    slots: Sequence[Mapping[str, Any]],
    packet_ids: Sequence[str],
    n_samples: int,
) -> Dict[Tuple[str, int], Mapping[str, Any]]:
    expected_keys = {(pid, si) for pid in packet_ids for si in range(n_samples)}
    n_expected = len(expected_keys)
    _require(len(slots) == n_expected, f"{arm_name}: expected {n_expected} unique slots, got {len(slots)}")
    by_key: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    for row in slots:
        _require(bool(row.get("is_r2_repeat", False)) is False, f"{arm_name}: R2 repeat slot leaked into summary slots")
        key = (str(row["packet_id"]), int(row["sample_idx"]))
        _require(key in expected_keys, f"{arm_name}: unexpected slot key {key}")
        _require(key not in by_key, f"{arm_name}: duplicate slot key {key}")
        for lk in ("loss_raw", "loss_rep_raw"):
            _require(lk in row, f"{arm_name} {key}: missing {lk}")
            lv = row[lk]
            _require(isinstance(lv, (int, float)) and math.isfinite(float(lv)), f"{arm_name} {key}: non-finite {lk}={lv}")
        for ik in ("sat_count", "sat_rep_count"):
            _require(ik in row and type(row[ik]) is int and row[ik] >= 0, f"{arm_name} {key}: bad {ik}")
        if arm_name == "Base_U_Replay":
            for bk in ("base_total_sn", "base_pr_lt15_total"):
                _require(bk in row and type(row[bk]) is int and row[bk] >= 0, f"{arm_name} {key}: missing/bad {bk}")
        else:
            rmsd_m = row["chain_mean_rmsd"]
            _require(isinstance(rmsd_m, (int, float)) and math.isfinite(float(rmsd_m)), f"{arm_name} {key}: non-finite rmsd")
            pc = row["per_chain_rmsd"]
            _require(isinstance(pc, Mapping) and len(pc) > 0, f"{arm_name} {key}: missing per_chain_rmsd")
            for ck, cv in pc.items():
                _require(isinstance(cv, (int, float)) and math.isfinite(float(cv)), f"{arm_name} {key} chain {ck}: non-finite")
            for ik in ("added_sn", "pr_lt15_added"):
                iv = row[ik]
                _require(type(iv) is int and iv >= 0, f"{arm_name} {key}: bad {ik}={iv!r}")
        by_key[key] = row
    _require(set(by_key.keys()) == expected_keys, f"{arm_name}: incomplete slot set")
    return by_key


def _compare_arm_packets_strict(
    a_pkt_means: Mapping[str, float],
    b_pkt_means: Mapping[str, float],
    packet_ids: Sequence[str],
) -> Dict[str, Any]:
    wins, ties, losses = [], [], []
    diffs: Dict[str, float] = {}
    for pid in packet_ids:
        va, vb = float(a_pkt_means[pid]), float(b_pkt_means[pid])
        diffs[pid] = va - vb
        if va < vb:
            wins.append(pid)
        elif va == vb:
            ties.append(pid)
        else:
            losses.append(pid)
    return {
        "n_wins": len(wins), "n_ties": len(ties), "n_losses": len(losses),
        "win_packets": wins, "tie_packets": ties, "loss_packets": losses,
        "per_packet_diff_a_minus_b": diffs,
    }


def evaluate_stage1b_gates(
    *,
    arm_slots: Mapping[str, Sequence[Mapping[str, Any]]],
    tech_gates: Mapping[str, bool],
    packet_ids: Sequence[str] = SELECTED_9N9C_OIDS,
    n_samples: int = 5,
    fixed_top1_idx: int = 2,
) -> Dict[str, Any]:
    for arm in ALL_EVAL_ARMS:
        _require(arm in arm_slots, f"Missing arm in arm_slots: {arm}")

    validated = {arm: _validate_arm_slots(arm, arm_slots[arm], packet_ids, n_samples) for arm in ALL_EVAL_ARMS}

    tech_r1 = bool(tech_gates.get("R1_zero_edit_replay", False))
    tech_r2 = bool(tech_gates.get("R2_pkt01_repeatability", False))
    tech_r3 = bool(tech_gates.get("R3_finite_bundles_and_entry_cancel", False))
    tech_all_pass = tech_r1 and tech_r2 and tech_r3

    arm_stats: Dict[str, Dict[str, Any]] = {}
    for arm in ALL_EVAL_ARMS:
        by_key = validated[arm]
        pkt_means: Dict[str, float] = {}
        top1_by_pkt: Dict[str, float] = {}
        all_losses: List[float] = []
        all_rep_losses: List[float] = []
        for pid in packet_ids:
            ls = [float(by_key[(pid, si)]["loss_raw"]) for si in range(n_samples)]
            lrep = [float(by_key[(pid, si)]["loss_rep_raw"]) for si in range(n_samples)]
            pkt_means[pid] = float(np.mean(np.asarray(ls, dtype=np.float64)))
            top1_by_pkt[pid] = float(by_key[(pid, fixed_top1_idx)]["loss_raw"])
            all_losses.extend(ls)
            all_rep_losses.extend(lrep)
        l20 = float(np.mean(np.asarray(all_losses, dtype=np.float64)))
        l20_rep = float(np.mean(np.asarray(all_rep_losses, dtype=np.float64)))
        l_top1 = float(np.mean(np.asarray(list(top1_by_pkt.values()), dtype=np.float64)))
        entry: Dict[str, Any] = {
            "n_slots": len(all_losses),
            "per_packet_mean5_loss_raw": pkt_means,
            "mean20_loss_raw": l20,
            "mean20_loss_rep_raw": l20_rep,
            "fixed_top1_secondary_per_packet_loss_raw": top1_by_pkt,
            "fixed_top1_secondary_mean4_loss_raw": l_top1,
        }
        if arm != "Base_U_Replay":
            rmsd20 = float(np.mean(np.asarray([float(by_key[k]["chain_mean_rmsd"]) for k in sorted(by_key)], dtype=np.float64)))
            chain_ids = sorted(next(iter(by_key.values()))["per_chain_rmsd"].keys())
            per_chain_mean20 = {
                cid: float(np.mean(np.asarray([float(by_key[k]["per_chain_rmsd"][cid]) for k in sorted(by_key)], dtype=np.float64)))
                for cid in chain_ids
            }
            max_chain_mean20 = max(per_chain_mean20.values())
            max_rmsd_single = max(float(by_key[k]["per_chain_rmsd"][cid]) for k in by_key for cid in chain_ids)
            added_sns = [int(by_key[k]["added_sn"]) for k in sorted(by_key)]
            pr_adds = [int(by_key[k]["pr_lt15_added"]) for k in sorted(by_key)]
            entry.update({
                "rmsd_mean20": rmsd20,
                "per_chain_rmsd_mean20": per_chain_mean20,
                "max_chain_rmsd_mean20": max_chain_mean20,
                "max_single_slot_chain_rmsd": max_rmsd_single,
                "mean20_added_sn": float(np.mean(np.asarray(added_sns, dtype=np.float64))),
                "count20_added_sn_pos": int(sum(1 for v in added_sns if v > 0)),
                "mean20_pr_lt15_added": float(np.mean(np.asarray(pr_adds, dtype=np.float64))),
            })
        arm_stats[arm] = entry

    base_l20 = arm_stats["Base_U_Replay"]["mean20_loss_raw"]
    valid_base_denom = bool(math.isfinite(base_l20) and base_l20 > 1e-12)
    if not valid_base_denom:
        return {
            "status": "INVALID_OR_ZERO_DENOM",
            "valid_base_denom": False,
            "tech_gates": {"R1": tech_r1, "R2": tech_r2, "R3": tech_r3, "all_pass": tech_all_pass},
            "site_M1_pass": False,
            "site_M2_pass": False,
            "pilot_blind_pass": False,
            "arm_stats": arm_stats,
        }

    for arm in STAGE1B_ARMS:
        arm_stats[arm]["rel_drop_vs_base"] = float((base_l20 - arm_stats[arm]["mean20_loss_raw"]) / base_l20)

    m1 = arm_stats["M1_Row63"]
    m1_vs_null = _compare_arm_packets_strict(m1["per_packet_mean5_loss_raw"], arm_stats["M1_Null192"]["per_packet_mean5_loss_raw"], packet_ids)
    m1_vs_anti = _compare_arm_packets_strict(m1["per_packet_mean5_loss_raw"], arm_stats["M1_Antisym"]["per_packet_mean5_loss_raw"], packet_ids)
    m1_checks = {
        "tech_all_pass": tech_all_pass,
        "loss_drop_ge_20pct": bool(m1["rel_drop_vs_base"] >= GATE_MIN_REL_DROP),
        "beats_null192_ge_3of4": bool(m1_vs_null["n_wins"] >= GATE_MIN_PKT_WINS),
        "beats_antisym_ge_3of4": bool(m1_vs_anti["n_wins"] >= GATE_MIN_PKT_WINS),
        "fold_mean20_le_2p5": bool(m1["rmsd_mean20"] <= GATE_MAX_RMSD_MEAN20),
        "fold_worst_chain_le_3p0": bool(m1["max_chain_rmsd_mean20"] <= GATE_MAX_CHAIN_RMSD_MEAN20),
        "sn_added_mean_le_3p0": bool(m1["mean20_added_sn"] <= GATE_MAX_ADDED_SN_MEAN20),
        "sn_added_pos_count_le_10": bool(m1["count20_added_sn_pos"] <= GATE_MAX_ADDED_SN_POS_COUNT),
        "pr_lt15_added_mean_le_3p0": bool(m1["mean20_pr_lt15_added"] <= GATE_MAX_PR_LT15_ADDED_MEAN20),
    }
    site_m1_pass = all(m1_checks.values())

    m2 = arm_stats["M2_PreCyc9_Row63"]
    m2_vs_null = _compare_arm_packets_strict(m2["per_packet_mean5_loss_raw"], arm_stats["M2_PreCyc9_Null192"]["per_packet_mean5_loss_raw"], packet_ids)
    m2_checks = {
        "tech_all_pass": tech_all_pass,
        "loss_drop_ge_20pct": bool(m2["rel_drop_vs_base"] >= GATE_MIN_REL_DROP),
        "beats_null192_ge_3of4": bool(m2_vs_null["n_wins"] >= GATE_MIN_PKT_WINS),
        "fold_mean20_le_2p5": bool(m2["rmsd_mean20"] <= GATE_MAX_RMSD_MEAN20),
        "fold_worst_chain_le_3p0": bool(m2["max_chain_rmsd_mean20"] <= GATE_MAX_CHAIN_RMSD_MEAN20),
        "sn_added_mean_le_3p0": bool(m2["mean20_added_sn"] <= GATE_MAX_ADDED_SN_MEAN20),
        "sn_added_pos_count_le_10": bool(m2["count20_added_sn_pos"] <= GATE_MAX_ADDED_SN_POS_COUNT),
        "pr_lt15_added_mean_le_3p0": bool(m2["mean20_pr_lt15_added"] <= GATE_MAX_PR_LT15_ADDED_MEAN20),
    }
    site_m2_pass = all(m2_checks.values())

    return {
        "status": "PASS_BLIND_FUNCTIONAL_GATE" if (site_m1_pass or site_m2_pass) else "STOP_AT_BLIND_DIAGNOSTIC",
        "valid_base_denom": True,
        "tech_gates": {"R1": tech_r1, "R2": tech_r2, "R3": tech_r3, "all_pass": tech_all_pass},
        "site_M1": {"pass": site_m1_pass, "checks": m1_checks, "vs_M1_Null192": m1_vs_null, "vs_M1_Antisym": m1_vs_anti},
        "site_M2": {"pass": site_m2_pass, "checks": m2_checks, "vs_M2_PreCyc9_Null192": m2_vs_null},
        "site_M1_pass": site_m1_pass,
        "site_M2_pass": site_m2_pass,
        "pilot_blind_pass": bool(site_m1_pass or site_m2_pass),
        "arm_stats": arm_stats,
    }


def reaggregate_gates_from_lock_dict(
    lock_obj: Mapping[str, Any],
    *,
    packet_ids: Sequence[str] = SELECTED_9N9C_OIDS,
    n_samples: int = 5,
    fixed_top1_idx: int = 2,
    expected_n_steps: int = 200,
) -> Dict[str, Any]:
    """Independently reconstruct `R3` and `gate_evaluation` purely from a persisted lock JSON dict (§109 #4)."""
    base_blk = lock_obj["base_u_replay"]
    packets = lock_obj["packets"]
    r2_blk = lock_obj["gate_r2_repeatability"]
    r1_blk = lock_obj["gate_r1_replay"]
    _require(r2_blk.get("excluded_from_summary_slots") is True, "R2 must declare excluded_from_summary_slots=True")

    arm_slots: Dict[str, List[Mapping[str, Any]]] = {"Base_U_Replay": list(base_blk["samples_20_slots"])}
    for arm in STAGE1B_ARMS:
        rows: List[Mapping[str, Any]] = []
        for pid in packet_ids:
            rows.extend(packets[pid]["arms"][arm]["samples"])
        arm_slots[arm] = rows

    r3_recomp = compute_r3_audit(
        expected_n_steps=expected_n_steps,
        expected_n_packets=len(packet_ids),
        tier_a_counter_dict=lock_obj["tier_a_counter"],
        base_guard_audit=base_blk["guard_audit"],
        base_dual_conf_audit=base_blk["dual_conf_6field_audit"],
        base_conf1=base_blk["conf_base_call1"],
        base_conf2=base_blk["conf_base_call2"],
        r2_guard_audit=r2_blk["guard_audit"],
        r2_conf_base=r2_blk["repeat_run"]["conf_base_trunk"],
        r2_conf_arm=r2_blk["repeat_run"]["conf_arm_trunk"],
        r2_parity_v2_2=r2_blk["repeat_run"]["active_vs_full_parity_v2_2"],
        r2_first_parity_v2_2=r2_blk["first_run"]["active_vs_full_parity_v2_2"],
        packet_logs=packets,
    )
    r1_ok = bool(
        r1_blk["cyc9_zero_edit_ss_max_abs_diff"] == 0.0
        and r1_blk["cyc9_zero_edit_zz_max_abs_diff"] == 0.0
        and r1_blk["base_u_raw_repro_max_abs_diff"] <= 1e-5
    )
    r2_ok = bool(r2_blk["passed"])
    gate_recomp = evaluate_stage1b_gates(
        arm_slots=arm_slots,
        tech_gates={
            "R1_zero_edit_replay": r1_ok,
            "R2_pkt01_repeatability": r2_ok,
            "R3_finite_bundles_and_entry_cancel": bool(r3_recomp["passed"]),
        },
        packet_ids=packet_ids,
        n_samples=n_samples,
        fixed_top1_idx=fixed_top1_idx,
    )
    return {"r3_audit": r3_recomp, "gate_evaluation": gate_recomp}


# ---------------------------------------------------------------------------
# 7. Atomic Exclusive Publishing, 0444 Freeze & Explicit Failure Marker (§109 #5!)
# ---------------------------------------------------------------------------


class ExclusiveRunPublisher:
    """Atomically claims a new exclusive `out_dir` at run start (ZERO TOCTOU race), stages artifacts,
    publishes & freezes `0444` with on-disk mode + SHA-256 verification, and writes `RUN_FAILED.json`
    (`0444`, cleaning all partial files) if ANY exception occurs before publish completes."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.staging = self.out_dir / "_staging"
        self.status_p = self.out_dir / "RUN_STATUS.json"
        self._staged_shas: Dict[str, str] = {}
        self._published_paths: List[Path] = []
        self._committed: bool = False

    def __enter__(self) -> "ExclusiveRunPublisher":
        # Atomic exclusive directory creation (fails immediately if dir/file/symlink exists!)
        os.mkdir(str(self.out_dir), 0o755)
        os.mkdir(str(self.staging), 0o700)
        write_exclusive_file_bytes(self.status_p, strict_json_dumps({"status": "IN_PROGRESS"}).encode("utf-8"))
        return self

    def stage_file(self, rel_name: str, writer_fn: Callable[[Path], None]) -> str:
        _require(not self._committed, "Cannot stage after commit")
        _require("/" not in rel_name and ".." not in rel_name and rel_name not in self._staged_shas, f"Invalid/dup filename: {rel_name}")
        sp = self.staging / rel_name
        writer_fn(sp)
        _require(sp.exists() and sp.is_file(), f"Writer did not create staged file {sp}")
        fsha = sha256_file(sp)
        self._staged_shas[rel_name] = fsha
        return fsha

    def commit_0444(self) -> Dict[str, Any]:
        _require(not self._committed and len(self._staged_shas) > 0, "Nothing staged or already committed")
        verified_manifest: Dict[str, Dict[str, Any]] = {}
        for rel_name, exp_sha in self._staged_shas.items():
            dst = self.out_dir / rel_name
            os.replace(str(self.staging / rel_name), str(dst))
            self._published_paths.append(dst)
            os.chmod(str(dst), 0o444)
            st_mode = stat.S_IMODE(dst.stat().st_mode)
            _require(st_mode == 0o444, f"Published file {rel_name} mode {oct(st_mode)} != 0o444")
            actual_sha = sha256_file(dst)
            _require(actual_sha == exp_sha, f"Published file {rel_name} SHA changed after publish")
            verified_manifest[rel_name] = {"mode": "0444", "size_bytes": int(dst.stat().st_size), "sha256": actual_sha}

        shutil.rmtree(str(self.staging))
        self.status_p.unlink()
        manifest_p = self.out_dir / "PUBLISH_MANIFEST.json"
        write_exclusive_file_bytes(
            manifest_p,
            strict_json_dumps({"status": "PUBLISHED_0444_VERIFIED", "files": verified_manifest}).encode("utf-8"),
        )
        self._published_paths.append(manifest_p)
        os.chmod(str(manifest_p), 0o444)
        _require(stat.S_IMODE(manifest_p.stat().st_mode) == 0o444, "PUBLISH_MANIFEST.json mode != 0o444")
        manifest_sha = sha256_file(manifest_p)
        self._committed = True
        return {"status": "PUBLISHED_0444_VERIFIED", "files": verified_manifest, "manifest_sha256": manifest_sha}

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._committed:
            manifest_p = self.out_dir / "PUBLISH_MANIFEST.json"
            seen = set()
            all_cleanup: List[Path] = []
            for pp in list(self._published_paths) + [manifest_p]:
                sp = str(pp)
                if sp not in seen:
                    seen.add(sp)
                    all_cleanup.append(pp)
            for pp in all_cleanup:
                # Independent chmod and unlink attempts: unlink NEVER gated on chmod succeeding!
                try:
                    os.chmod(str(pp), 0o600)
                except OSError:
                    pass
                try:
                    if pp.exists() or pp.is_symlink():
                        pp.unlink()
                except OSError:
                    pass
            if self.staging.exists():
                shutil.rmtree(str(self.staging), ignore_errors=True)
            if self.status_p.exists():
                try:
                    self.status_p.unlink()
                except OSError:
                    pass
            fail_p = self.out_dir / "RUN_FAILED.json"
            err_t = exc_type.__name__ if exc_type is not None else "UncommittedRun"
            err_m = str(exc) if exc is not None else "Run exited without commit_0444()"
            fail_payload: Dict[str, Any] = {"status": "FAILED", "error_type": err_t, "error_message": err_m}
            if isinstance(exc, ParityVerificationError) and isinstance(exc.parity_summary, Mapping):
                fail_payload["numerical_failure_summary"] = dict(exc.parity_summary)
            try:
                write_exclusive_file_bytes(fail_p, strict_json_dumps(fail_payload).encode("utf-8"))
                os.chmod(str(fail_p), 0o444)
            except OSError:
                pass
        return False


def publish_exclusive_artifacts_0444(
    out_dir: Path,
    file_payloads: Mapping[str, Callable[[Path], None]],
) -> Dict[str, Any]:
    with ExclusiveRunPublisher(out_dir) as pub:
        for rel_name, writer_fn in file_payloads.items():
            pub.stage_file(rel_name, writer_fn)
        return pub.commit_0444()


# ---------------------------------------------------------------------------
# 8. Pure CPU Synthetic `--smoke_test` (ZERO Real Data, Checkpoints, Sealed Paths, or GPU!)
# ---------------------------------------------------------------------------


def _build_synthetic_protenix_fixture(seed: int = 20261229) -> Dict[str, Any]:
    seed_all_rngs(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)

    n_tok, atoms_per_tok = 12, 2
    n_atom = n_tok * atoms_per_tok
    c_z, c_s, c_s_in, no_bins = 16, 16, 20, 8

    asym_id = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    entity_id = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    sym_id = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long)
    res_idx = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], dtype=torch.long)
    tok_idx = torch.arange(n_tok, dtype=torch.long)
    a2t = torch.arange(n_tok, dtype=torch.long).repeat_interleave(atoms_per_tok)
    is_p_atom = (asym_id[a2t] < 2).long()
    is_r_atom = (asym_id[a2t] == 2).long()

    atom_names: List[str] = []
    rep_mask = torch.zeros(n_atom, dtype=torch.long)
    centre_mask = torch.zeros(n_atom, dtype=torch.long)
    for ti in range(n_tok):
        atom_names.extend(["CA", "CB"] if ti < 8 else ["C1'", "C4"])
        centre_mask[2 * ti] = 1
        rep_mask[2 * ti + 1] = 1

    ref_chars = torch.zeros((n_atom, 4, 64), dtype=torch.float32)
    for ai, nm in enumerate(atom_names):
        for ci, ch in enumerate(nm[:4]):
            ref_chars[ai, ci, ord(ch) - 32] = 1.0
        for ci in range(len(nm), 4):
            ref_chars[ai, ci, 0] = 1.0

    ref_pos = torch.randn((n_atom, 3), generator=g, dtype=torch.float32) * 4.0
    ref_elem = torch.zeros((n_atom, 128), dtype=torch.float32)
    ref_elem[:, 6] = 1.0

    feat: Dict[str, Any] = {
        "token_index": tok_idx, "residue_index": res_idx, "asym_id": asym_id, "entity_id": entity_id, "sym_id": sym_id,
        "ref_pos": ref_pos, "ref_charge": torch.zeros((n_atom,), dtype=torch.float32),
        "ref_mask": torch.ones((n_atom,), dtype=torch.float32), "ref_element": ref_elem,
        "ref_atom_name_chars": ref_chars, "ref_space_uid": a2t.clone(),
        "atom_to_token_idx": a2t, "atom_to_tokatom_idx": torch.arange(atoms_per_tok, dtype=torch.long).repeat(n_tok),
        "is_protein": is_p_atom, "is_rna": is_r_atom,
        "is_dna": torch.zeros(n_atom, dtype=torch.long), "is_ligand": torch.zeros(n_atom, dtype=torch.long),
        "has_frame": torch.ones(n_tok, dtype=torch.long),
        "distogram_rep_atom_mask": rep_mask, "centre_atom_mask": centre_mask,
        "plddt_m_rep_atom_mask": rep_mask.clone(), "pae_rep_atom_mask": rep_mask.clone(),
    }

    seed_all_rngs(seed)
    relpe = RelativePositionEncoding(c_z=c_z).eval()
    dhead = DistogramHead(c_z=c_z, no_bins=no_bins).eval()
    pf_blk = PairformerBlock(
        n_heads=2, c_z=c_z, c_s=c_s, c_hidden_mul=16, c_hidden_pair_att=8, no_heads_pair=2, num_intermediate_factor=2, dropout=0.0
    ).eval()
    dmod = DiffusionModule(
        sigma_data=16.0, c_atom=16, c_atompair=8, c_token=32, c_s=c_s, c_z=c_z, c_s_inputs=c_s_in,
        atom_encoder={"n_blocks": 1, "n_heads": 2},
        transformer={"n_blocks": 1, "n_heads": 2, "drop_path_rate": 0.0},
        atom_decoder={"n_blocks": 1, "n_heads": 2},
    ).eval()
    ch = ConfidenceHead(
        n_blocks=1, c_s=c_s, c_z=c_z, c_s_inputs=c_s_in, b_pae=64, b_pde=64, b_plddt=50, b_resolved=2, max_atoms_per_token=2
    ).eval()

    modules = {"relpe": relpe, "dhead": dhead, "pf_blk": pf_blk, "dmod": dmod, "ch": ch}
    g_ov = torch.Generator(device="cpu").manual_seed(seed + 777)
    with torch.no_grad():
        for mname in sorted(modules.keys()):
            for _, p in modules[mname].named_parameters():
                if float(p.detach().abs().max().item()) == 0.0:
                    p.copy_(torch.randn(p.shape, generator=g_ov, dtype=p.dtype) * 0.15)
        dhead.linear.weight.copy_(torch.randn((no_bins, c_z), generator=g_ov, dtype=torch.float32) * 0.4)
        bias_init = torch.zeros((no_bins,), dtype=torch.float32)
        bias_init[no_bins - 2 :] = 2.0
        dhead.linear.bias.copy_(bias_init)
    for m in modules.values():
        m.requires_grad_(False)

    feat = relpe.generate_relp(feat)
    feat = update_input_feature_dict(feat)

    s_inputs = torch.randn((n_tok, c_s_in), generator=g, dtype=torch.float32)
    s_cur_cyc9 = torch.randn((n_tok, c_s), generator=g, dtype=torch.float32)
    z_post_cyc9 = torch.randn((n_tok, n_tok, c_z), generator=g, dtype=torch.float32)
    with torch.no_grad():
        ss_base, zz_base = pf_blk(
            s_cur_cyc9.clone(), z_post_cyc9.clone(),
            pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None,
        )

    mock_cfgs = SimpleNamespace(
        loss=SimpleNamespace(
            pae=SimpleNamespace(min_bin=0.0, max_bin=32.0, no_bins=64),
            pde=SimpleNamespace(min_bin=0.0, max_bin=32.0, no_bins=64),
            plddt=SimpleNamespace(min_bin=0.0, max_bin=1.0, no_bins=50),
            distogram=SimpleNamespace(min_bin=2.3125, max_bin=21.6875, no_bins=no_bins),
        ),
        metrics=SimpleNamespace(clash=SimpleNamespace(af3_clash_threshold=1.1)),
    )

    synth_packet = {
        "opaque_id": "pkt_01",
        "denom_k": 3.0,
        "restraints": [
            {"entity_a": 0, "res_a": 1, "atom_a": "CA", "entity_b": 1, "res_b": 1, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 2, "atom_a": "CA", "entity_b": 1, "res_b": 2, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 3, "atom_a": "CA", "entity_b": 1, "res_b": 4, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
        ],
    }

    sched = torch.tensor([16.0, 8.0, 2.0, 0.0], dtype=torch.float32)
    g_tp = torch.Generator(device="cpu").manual_seed(seed + 999)
    n_steps_s, batch_s = 3, 2
    rots = []
    for _ in range(n_steps_s):
        M = torch.randn((batch_s, 3, 3), generator=g_tp, dtype=torch.float32)
        Q, R = torch.linalg.qr(M)
        ds = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
        ds = torch.where(ds == 0, torch.ones_like(ds), ds)
        Q = Q * ds.unsqueeze(-2)
        det = torch.linalg.det(Q)
        Q[..., :, 0] *= torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det)).unsqueeze(-1)
        rots.append(Q)
    tape = {
        "schedule": sched,
        "eps0": torch.randn((batch_s, n_atom, 3), generator=g_tp, dtype=torch.float32),
        "rotation": torch.stack(rots, dim=0),
        "translation": torch.randn((n_steps_s, batch_s, 1, 3), generator=g_tp, dtype=torch.float32),
        "eps": torch.randn((n_steps_s, batch_s, n_atom, 3), generator=g_tp, dtype=torch.float32),
    }

    return {
        "feat": feat, "atom_names": atom_names, "modules": modules,
        "s_inputs": s_inputs, "s_cur_cyc9": s_cur_cyc9, "z_post_cyc9": z_post_cyc9,
        "ss_base": ss_base, "zz_base": zz_base, "mock_cfgs": mock_cfgs,
        "packet": synth_packet, "copy_counts": {0: 2, 1: 1}, "tape": tape, "n_steps": n_steps_s,
    }


def _expect_raises(fn: Callable[[], Any], label: str) -> str:
    try:
        fn()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    raise AssertionError(f"Expected failure did NOT trigger for negative test: {label}")


def run_cpu_smoke_test(smoke_out: Optional[str]) -> Dict[str, Any]:
    """Deterministic pure-CPU synthetic test suite (UID 65534, ZERO real data/ckpt/sealed paths/GPU)."""
    _reject_optimized_mode()
    _require_nobody_uid()
    _require(not torch.cuda.is_available(), "CPU smoke test must run with GPU hidden (CUDA_VISIBLE_DEVICES='')")
    if smoke_out is not None:
        _require_non_overwrite(Path(smoke_out))

    torch.use_deterministic_algorithms(True)
    seed_all_rngs(20261229)

    code_sha = sha256_file(Path(__file__))
    fix = _build_synthetic_protenix_fixture(seed=20261229)
    feat = fix["feat"]
    mods = fix["modules"]
    dhead: DistogramHead = mods["dhead"]
    pf_blk: PairformerBlock = mods["pf_blk"]
    dmod: DiffusionModule = mods["dmod"]
    ch: ConfidenceHead = mods["ch"]
    model_params_sha = sha256_state_dict_modules(mods)
    target_key = "synth_card2c_stage1b_v2"
    msa_tape_sha = hashlib.sha256(b"synth_msa_tape_v2").hexdigest()
    sched_sha = sha256_tensor(fix["tape"]["schedule"])
    tape4_sha = sha256_tape4_compat(fix["tape"])

    neg_results: Dict[str, str] = {}

    # --- Test 1: Atom-to-token masks + zero-denom diff JSON safety ---
    tok_info = derive_token_polymer_masks(feat, n_tokens=12)
    _require(tok_info["n_prot_tokens"] == 8 and tok_info["n_rna_tokens"] == 4 and tok_info["n_other_tokens"] == 0, "Bad token split")
    bad_f1 = dict(feat); bp = feat["is_protein"].clone(); br = feat["is_rna"].clone(); bp[1] = 0; br[1] = 1
    bad_f1["is_protein"], bad_f1["is_rna"] = bp, br
    neg_results["t1_mixed_intra_token"] = _expect_raises(lambda: derive_token_polymer_masks(bad_f1, 12), "mixed intra-token")
    bad_f2 = dict(feat); ba = feat["atom_to_token_idx"].clone(); ba[ba == 11] = 10; bad_f2["atom_to_token_idx"] = ba
    neg_results["t1_uncovered_token"] = _expect_raises(lambda: derive_token_polymer_masks(bad_f2, 12), "uncovered token")
    bad_f3 = dict(feat); br3 = feat["is_rna"].clone(); br3[0] = 1; bad_f3["is_rna"] = br3
    neg_results["t1_overlap_prot_rna"] = _expect_raises(lambda: derive_token_polymer_masks(bad_f3, 12), "overlap prot/rna")

    zero_diff_m = _tensor_diff_metrics(torch.ones(4), torch.zeros(4))
    _require(zero_diff_m["rel_l2_defined"] is False and zero_diff_m["rel_l2_diff"] is None, f"Bad zero-denom diff: {zero_diff_m}")
    _ = strict_json_dumps(zero_diff_m)

    # --- Test 2: Distogram proxy & copy-swap invariance ---
    proxy64 = get_distogram_proxy_bin_info(2.3125, 21.6875, 64, 18.0)
    proxy_s = get_distogram_proxy_bin_info(2.3125, 21.6875, 8, 18.0)
    pkt_res = resolve_packet_tokens_and_potentials(
        fix["packet"], ent_tok=feat["entity_id"].numpy(), res_tok=feat["residue_index"].numpy(),
        a2t=feat["atom_to_token_idx"].numpy(), atom_names=fix["atom_names"],
        distogram_rep_atom_mask=feat["distogram_rep_atom_mask"].numpy(),
        expected_copy_counts=fix["copy_counts"], expected_n_restraints=3, expected_denom_k=3.0,
    )
    p_vals = torch.tensor([0.11, 0.73, 0.29, 0.64, 0.42, 0.19], dtype=torch.float32)
    s_orig = _compute_s_agg(p_vals, pkt_res["restraint_pair_indices"])
    s_swap = _compute_s_agg(p_vals, [list(reversed(g)) for g in pkt_res["restraint_pair_indices"]])
    copy_swap_diff = float((s_orig - s_swap).abs().max().item())
    _require(copy_swap_diff == 0.0, f"S_agg copy-swap diff: {copy_swap_diff}")

    # --- Test 3: Bases, 2x2 counterexample, optimization, cap branch, SAME-SEED zero-row Null invariance (§109 #3!), 64x256 synthetic matrix ---
    w_ce = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    v_ce = torch.tensor([1.0, -2.0], dtype=torch.float64)
    ce_bin_mean = float((w_ce @ v_ce).mean().item())
    _require(abs(ce_bin_mean - (-1.5)) <= 1e-12, "Counterexample failed")

    bases = build_canonical_subspace_bases(dhead.linear.weight, expect_shape=(8, 16), expect_rank_raw=8, expect_rank_centered=7)
    rms_m1 = compute_rms_cross_f64(fix["zz_base"], tok_info["token_is_protein"], tok_info["token_is_rna"])
    m1_row = optimize_row_space_delta_z(
        distogram_head=dhead, z_src=fix["zz_base"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], denom_k=pkt_res["denom_k"],
        bin_mask=proxy_s["bin_mask"], v_row_f32=bases["v_row_f32"], rms_cross=rms_m1, tau=TAU_CAP, steps=40, lr=0.1,
        enforce_legacy_1e6=True,
        parity_context={"packet_id": "pkt_01", "arm_id": "M1_Row63", "site": "M1_post_trunk", "is_r2_repeat": False},
    )
    _require(m1_row["loss_opt_final"] < m1_row["loss_opt_init"], "Row opt did not reduce loss")
    _require(
        m1_row["active_vs_full_parity_v2_2"]["legacy_1e6_passed"] is True
        and m1_row["active_vs_full_parity_v2_2"]["v2_1_full_passed"] is True
        and m1_row["active_vs_full_parity_v2_2"]["context"] == {"packet_id": "pkt_01", "arm_id": "M1_Row63", "site": "M1_post_trunk", "is_r2_repeat": False},
        "Unit-scale smoke failed legacy 1e-6 or context",
    )

    # §119 Comprehensive v2.2 parity tests: small/large magnitude, near-cancellation, 10 vs 4096 rows,
    # frexp sub-power-of-2 boundary, high-mag |R|=92 8-9 ULP pass, |R|=1 2^-17 floor pass, 32*h vs 33*h,
    # Codex #1 Counterexample #1 (R=(96,0) bin-1 2^-13 local reject), Counterexample #3 (R=(128,128) shared
    # shift 3-way prob reject), sole norm/abs_cap/3-residual rejects, dtype/index/input/mask/bias/NaN rejects!
    _require(floored_fp32_spacing(16.0 - 2.0**-24) == 2.0**-20, "frexp boundary below 16 failed")
    _require(floored_fp32_spacing(16.0) == 2.0**-19, "frexp boundary at 16 failed")
    _require(floored_fp32_spacing(0.0) == 2.0**-23 and floored_fp32_spacing(-0.25) == 2.0**-23, "frexp floor <1 failed")
    _require(floored_fp32_spacing(92.455674) == 2.0**-17, "frexp at 92.46 failed")

    g_p = torch.Generator(device="cpu").manual_seed(20261231)
    dhead_p = DistogramHead(c_z=256, no_bins=64).eval()
    with torch.no_grad():
        dhead_p.linear.weight.copy_(torch.randn((64, 256), generator=g_p, dtype=torch.float32) * 0.3)
        dhead_p.linear.bias.copy_(torch.randn((64,), generator=g_p, dtype=torch.float32) * 0.2)
    dhead_p.requires_grad_(False)

    def _run_parity_case(scale_val: float, n_grid: int, near_cancel: bool = False) -> Dict[str, Any]:
        u_p = [(0, n_grid - 1 - k) for k in range(10)]
        ii_p = torch.tensor([x[0] for x in u_p], dtype=torch.long)
        jj_p = torch.tensor([x[1] for x in u_p], dtype=torch.long)
        z_s = torch.randn((n_grid, n_grid, 256), generator=g_p, dtype=torch.float32) * scale_val
        v_p = torch.randn((10, 256), generator=g_p, dtype=torch.float32) * (scale_val * 0.5)
        if near_cancel:
            z_s[jj_p, ii_p] = -(z_s[ii_p, jj_p] + 2.0 * v_p) + 1e-3
        dz_p = torch.zeros_like(z_s)
        dz_p[ii_p, jj_p] = v_p
        dz_p[jj_p, ii_p] = v_p
        z_ed = z_s + dz_p
        x_ij_p = z_s[ii_p, jj_p] + v_p
        x_ji_p = z_s[jj_p, ii_p] + v_p
        with torch.no_grad():
            l_act = dhead_p.linear(x_ij_p) + dhead_p.linear(x_ji_p)
            l_full = dhead_p(z_ed)
        return verify_active_vs_full_distogram_parity(
            distogram_head=dhead_p, dz=dz_p, z_edit=z_ed, u_active=u_p,
            x_ij_act=x_ij_p, x_ji_act=x_ji_p, logits_act=l_act, full_logits_edit=l_full, bin_mask=proxy64["bin_mask"],
            parity_context={"packet_id": "synth", "arm_id": f"scale_{scale_val}", "site": "synth", "is_r2_repeat": False},
        )

    p_small = _run_parity_case(0.05, 16, near_cancel=False)
    p_large_4096 = _run_parity_case(2.0, 64, near_cancel=False)
    p_near_cancel = _run_parity_case(0.5, 16, near_cancel=True)
    neg_results["parity_extreme_near_cancel_catastrophic_rejected"] = _expect_raises(
        lambda: _run_parity_case(2.0, 16, near_cancel=True), "extreme near-cancellation"
    )

    u_b = [(0, 1)]
    ii_b, jj_b = torch.tensor([0]), torch.tensor([1])
    dh_b = DistogramHead(c_z=4, no_bins=4).eval()
    with torch.no_grad():
        dh_b.linear.weight.copy_(torch.eye(4, dtype=torch.float32))
        dh_b.linear.bias.copy_(torch.zeros((4,), dtype=torch.float32))
    dh_b.requires_grad_(False)
    bm_b = torch.tensor([True, False, False, False])

    def _run_vec_err_case(
        ref_vec: Sequence[float],
        delta_act_vec: Sequence[float],
        delta_full_ij_vec: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        delta_full_ji_vec: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        bmask: torch.Tensor = bm_b,
        ctx_tag: str = "vec_case",
    ) -> Dict[str, Any]:
        z_s = torch.zeros((4, 4, 4), dtype=torch.float32)
        v_b = torch.tensor([[0.5 * float(x) for x in ref_vec]], dtype=torch.float32)
        dz_b = torch.zeros_like(z_s); dz_b[0, 1] = v_b[0]; dz_b[1, 0] = v_b[0]
        z_ed = z_s + dz_b
        x_ij_b = z_s[ii_b, jj_b] + v_b
        x_ji_b = z_s[jj_b, ii_b] + v_b
        with torch.no_grad():
            l_act = dh_b.linear(x_ij_b) + dh_b.linear(x_ji_b)
            l_full = dh_b(z_ed)
        l_act_mod = (l_act.double() + torch.tensor([delta_act_vec], dtype=torch.float64)).to(torch.float32)
        l_full_mod = l_full.clone()
        l_full_mod[0, 1] = (l_full[0, 1].double() + torch.tensor(delta_full_ij_vec, dtype=torch.float64)).to(torch.float32)
        l_full_mod[1, 0] = (l_full[1, 0].double() + torch.tensor(delta_full_ji_vec, dtype=torch.float64)).to(torch.float32)
        return verify_active_vs_full_distogram_parity(
            distogram_head=dh_b, dz=dz_b, z_edit=z_ed, u_active=u_b,
            x_ij_act=x_ij_b, x_ji_act=x_ji_b, logits_act=l_act_mod, full_logits_edit=l_full_mod, bin_mask=bmask,
            parity_context={"packet_id": "synth", "arm_id": ctx_tag, "site": "synth", "is_r2_repeat": False},
        )

    # Positive v2.2 boundary cases required by §119
    p_high_mag_92 = _run_vec_err_case(
        ref_vec=(92.0, 0.0, 0.0, 0.0),
        delta_act_vec=(3.0 * 2.0**-17, 0.0, 0.0, 0.0),
        delta_full_ji_vec=(9.0 * 2.0**-17, 0.0, 0.0, 0.0),
        ctx_tag="high_mag_92_9ulp",
    )
    _require(
        p_high_mag_92["passed"] is True
        and p_high_mag_92["v2_1_abs_5e5_passed"] is False
        and p_high_mag_92["v2_1_full_passed"] is False
        and p_high_mag_92["legacy_1e6_passed"] is False,
        f"High-mag |R|=92 positive check failed: {p_high_mag_92}",
    )
    # |R_b|=1.0 with 2^-17 error must pass via 5e-5 floor (would fail naive 32*2^-23 without floor!)
    p_floor_r1_2m17 = _run_vec_err_case(
        ref_vec=(1.0, 0.0, 0.0, 0.0),
        delta_act_vec=(2.0**-17, 0.0, 0.0, 0.0),
        ctx_tag="floor_r1_2m17",
    )
    _require(
        p_floor_r1_2m17["passed"] is True and p_floor_r1_2m17["v2_1_full_passed"] is True and p_floor_r1_2m17["legacy_1e6_passed"] is False,
        f"|R|=1 2^-17 floor pass failed: {p_floor_r1_2m17}",
    )
    # Exact 32*h_b pass vs 33*h_b reject at |R_b|=64.0 (h_b = 2^-17; 32*h = 2^-12 = 2.44140625e-4)
    p_exact_32h_pass = _run_vec_err_case(
        ref_vec=(64.0, 0.0, 0.0, 0.0),
        delta_act_vec=(32.0 * 2.0**-17, 0.0, 0.0, 0.0),
        ctx_tag="exact_32h_r64",
    )
    _require(
        p_exact_32h_pass["passed"] is True and p_exact_32h_pass["max_local_ratio"]["act_minus_ref"] == 1.0,
        f"Exact 32*h pass failed: {p_exact_32h_pass}",
    )

    def _expect_parity_flags(fn: Callable[[], Any], label: str, expected_false_keys: Sequence[str], expected_true_keys: Sequence[str]) -> str:
        try:
            fn()
        except ParityVerificationError as exc:
            ps = exc.parity_summary
            for fk in expected_false_keys:
                _require(ps[fk] is False, f"{label}: expected {fk}=False, got {ps[fk]}")
            for tk in expected_true_keys:
                _require(ps[tk] is True, f"{label}: expected {tk}=True, got {ps[tk]}")
            return f"ParityVerificationError:{label}:flags_verified"
        raise AssertionError(f"Expected ParityVerificationError for {label}, but succeeded!")

    # 33*h_b at |R|=64 -> SOLE local_spacing violation!
    neg_results["parity_fail_local_only_33h_at_R64"] = _expect_parity_flags(
        lambda: _run_vec_err_case(ref_vec=(64.0, 0.0, 0.0, 0.0), delta_act_vec=(33.0 * 2.0**-17, 0.0, 0.0, 0.0), ctx_tag="33h_r64"),
        "33h_r64",
        expected_false_keys=("passed", "local_spacing_bound_passed"),
        expected_true_keys=("floored_norm_bound_passed", "abs_cap_bound_passed", "proxy_prob_bound_passed"),
    )
    # §119 Counterexample #1: R=(96, 0, 0, 0), bin 1 shifted by 2^-13 -> SOLE local_spacing violation!
    neg_results["parity_fail_local_only_ce1_R96_zero_bin_2m13"] = _expect_parity_flags(
        lambda: _run_vec_err_case(ref_vec=(96.0, 0.0, 0.0, 0.0), delta_act_vec=(0.0, 2.0**-13, 0.0, 0.0), ctx_tag="ce1_r96_bin1"),
        "ce1_r96_bin1",
        expected_false_keys=("passed", "local_spacing_bound_passed"),
        expected_true_keys=("floored_norm_bound_passed", "abs_cap_bound_passed", "proxy_prob_bound_passed"),
    )
    # §119 Counterexample #3: R=(128, 128, -100, -100), A & F BOTH shifted (+2^-12, -2^-12) ->
    # |q(A)-q(F)| == 0, yet |q(A)-q(R)| = |q(F)-q(R)| ≈ 1.2207e-4 > 1e-4 -> SOLE 3-way prob violation!
    neg_results["parity_fail_3way_prob_only_ce3_R128_shared_shift"] = _expect_parity_flags(
        lambda: _run_vec_err_case(
            ref_vec=(128.0, 128.0, -100.0, -100.0),
            delta_act_vec=(2.0**-12, -2.0**-12, 0.0, 0.0),
            delta_full_ij_vec=(2.0**-12, -2.0**-12, 0.0, 0.0),
            delta_full_ji_vec=(2.0**-12, -2.0**-12, 0.0, 0.0),
            ctx_tag="ce3_r128_shared_prob",
        ),
        "ce3_r128_shared_prob",
        expected_false_keys=("passed", "proxy_prob_bound_passed"),
        expected_true_keys=("floored_norm_bound_passed", "abs_cap_bound_passed", "local_spacing_bound_passed"),
    )
    # Sole floored_norm violation at R=(2, 0, 0, 0), delta = 2.1e-5 (norm=1.05e-5 > 1e-5; abs<=5e-5; prob<=1e-5)
    neg_results["parity_fail_floored_norm_only_R2"] = _expect_parity_flags(
        lambda: _run_vec_err_case(ref_vec=(2.0, 0.0, 0.0, 0.0), delta_act_vec=(2.1e-5, 0.0, 0.0, 0.0), ctx_tag="norm_only_r2"),
        "norm_only_r2",
        expected_false_keys=("passed", "floored_norm_bound_passed"),
        expected_true_keys=("abs_cap_bound_passed", "local_spacing_bound_passed", "proxy_prob_bound_passed"),
    )
    # Sole abs_cap violation at R=(256, 0, 0, 0), delta = 20 * 2^-15 = 6.1035e-4 (> 5e-4; < 32*2^-15 = 9.77e-4; norm=2.38e-6 <= 1e-5; dq=0)
    neg_results["parity_fail_abs_cap_only_R256"] = _expect_parity_flags(
        lambda: _run_vec_err_case(ref_vec=(256.0, 0.0, 0.0, 0.0), delta_act_vec=(20.0 * 2.0**-15, 0.0, 0.0, 0.0), ctx_tag="abs_cap_only_r256"),
        "abs_cap_only_r256",
        expected_false_keys=("passed", "abs_cap_bound_passed"),
        expected_true_keys=("floored_norm_bound_passed", "local_spacing_bound_passed", "proxy_prob_bound_passed"),
    )
    # Full-minus-ref independent rejection (A == R exact, F_ji shifted by 33*2^-17 at R=64)
    neg_results["parity_fail_full_minus_ref_independent"] = _expect_parity_flags(
        lambda: _run_vec_err_case(
            ref_vec=(64.0, 0.0, 0.0, 0.0),
            delta_act_vec=(0.0, 0.0, 0.0, 0.0),
            delta_full_ji_vec=(33.0 * 2.0**-17, 0.0, 0.0, 0.0),
            ctx_tag="full_minus_ref_only",
        ),
        "full_minus_ref_only",
        expected_false_keys=("passed", "local_spacing_bound_passed"),
        expected_true_keys=("floored_norm_bound_passed", "abs_cap_bound_passed", "proxy_prob_bound_passed"),
    )
    # Act-minus-full independent rejection (A shifted +18*2^-17, F_ji shifted -18*2^-17 at R=64 => A-R=18h<=32h, F-R=18h<=32h, A-F=36h>32h!)
    neg_results["parity_fail_act_minus_full_independent"] = _expect_parity_flags(
        lambda: _run_vec_err_case(
            ref_vec=(64.0, 0.0, 0.0, 0.0),
            delta_act_vec=(18.0 * 2.0**-17, 0.0, 0.0, 0.0),
            delta_full_ji_vec=(-18.0 * 2.0**-17, 0.0, 0.0, 0.0),
            ctx_tag="act_minus_full_only",
        ),
        "act_minus_full_only",
        expected_false_keys=("passed", "local_spacing_bound_passed"),
        expected_true_keys=("floored_norm_bound_passed", "abs_cap_bound_passed", "proxy_prob_bound_passed"),
    )
    z_t = torch.zeros((4, 4, 4), dtype=torch.float32); v_t = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    dz_t = torch.zeros_like(z_t); dz_t[0, 1] = v_t[0]; dz_t[1, 0] = v_t[0]
    z_ed_t = z_t + dz_t
    with torch.no_grad():
        la_t = dh_b.linear(z_ed_t[ii_b, jj_b]) + dh_b.linear(z_ed_t[jj_b, ii_b])
        lf_t = dh_b(z_ed_t)
    neg_results["parity_non_fp32_dtype_rejected"] = _expect_raises(
        lambda: verify_active_vs_full_distogram_parity(
            distogram_head=dh_b, dz=dz_t, z_edit=z_ed_t, u_active=u_b,
            x_ij_act=z_ed_t[ii_b, jj_b].double(), x_ji_act=z_ed_t[jj_b, ii_b], logits_act=la_t, full_logits_edit=lf_t, bin_mask=bm_b,
        ),
        "parity non-fp32 dtype",
    )
    neg_results["parity_mismatched_index_rejected"] = _expect_raises(
        lambda: verify_active_vs_full_distogram_parity(
            distogram_head=dh_b, dz=dz_t, z_edit=z_ed_t, u_active=[(0, 2)],
            x_ij_act=z_ed_t[ii_b, jj_b], x_ji_act=z_ed_t[jj_b, ii_b], logits_act=la_t, full_logits_edit=lf_t, bin_mask=bm_b,
        ),
        "parity mismatched index",
    )
    neg_results["parity_input_fp32_mismatch_rejected"] = _expect_raises(
        lambda: verify_active_vs_full_distogram_parity(
            distogram_head=dh_b, dz=dz_t, z_edit=z_ed_t, u_active=u_b,
            x_ij_act=z_ed_t[ii_b, jj_b] + 1e-4, x_ji_act=z_ed_t[jj_b, ii_b], logits_act=la_t, full_logits_edit=lf_t, bin_mask=bm_b,
        ),
        "parity input fp32 mismatch",
    )
    dz_leak = dz_t.clone(); dz_leak[2, 3] = 1e-4; dz_leak[3, 2] = 1e-4
    neg_results["parity_outside_active_mask_nonzero_rejected"] = _expect_raises(
        lambda: verify_active_vs_full_distogram_parity(
            distogram_head=dh_b, dz=dz_leak, z_edit=z_t + dz_leak, u_active=u_b,
            x_ij_act=z_ed_t[ii_b, jj_b], x_ji_act=z_ed_t[jj_b, ii_b], logits_act=la_t, full_logits_edit=lf_t, bin_mask=bm_b,
        ),
        "parity outside mask nonzero",
    )
    with torch.no_grad():
        dh_b_bias = DistogramHead(c_z=4, no_bins=4).eval()
        dh_b_bias.linear.weight.copy_(torch.eye(4, dtype=torch.float32))
        dh_b_bias.linear.bias.copy_(torch.tensor([0.5, -0.25, 0.1, -0.1], dtype=torch.float32))
        la_tb = dh_b_bias.linear(z_ed_t[ii_b, jj_b]) + dh_b_bias.linear(z_ed_t[jj_b, ii_b])
        lf_tb = dh_b_bias(z_ed_t)
    neg_results["parity_missing_bias_rejected"] = _expect_raises(
        lambda: verify_active_vs_full_distogram_parity(
            distogram_head=dh_b_bias, dz=dz_t, z_edit=z_ed_t, u_active=u_b,
            x_ij_act=z_ed_t[ii_b, jj_b], x_ji_act=z_ed_t[jj_b, ii_b],
            logits_act=la_tb - dh_b_bias.linear.bias, full_logits_edit=lf_tb, bin_mask=bm_b,
        ),
        "parity missing bias",
    )
    la_nan = la_t.clone(); la_nan[0, 0] = float("nan")
    neg_results["parity_nonfinite_nan_rejected"] = _expect_raises(
        lambda: verify_active_vs_full_distogram_parity(
            distogram_head=dh_b, dz=dz_t, z_edit=z_ed_t, u_active=u_b,
            x_ij_act=z_ed_t[ii_b, jj_b], x_ji_act=z_ed_t[jj_b, ii_b], logits_act=la_nan, full_logits_edit=lf_t, bin_mask=bm_b,
        ),
        "parity nan",
    )

    m1_cap = optimize_row_space_delta_z(
        distogram_head=dhead, z_src=fix["zz_base"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], denom_k=pkt_res["denom_k"],
        bin_mask=proxy_s["bin_mask"], v_row_f32=bases["v_row_f32"], rms_cross=rms_m1, tau=0.05, steps=20, lr=0.2,
        enforce_legacy_1e6=True,
        parity_context={"packet_id": "pkt_01", "arm_id": "M1_Row63_cap", "site": "M1_post_trunk", "is_r2_repeat": False},
    )
    _require(m1_cap["n_capped_pairs"] == len(pkt_res["u_active"]), "Cap branch did not clamp all pairs")
    _require(m1_cap["active_vs_full_parity_v2_2"]["legacy_1e6_passed"] is True, "Unit-scale m1_cap failed legacy 1e-6")

    m1_null = construct_null_delta_z(
        distogram_head=dhead, z_src=fix["zz_base"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], bin_mask=proxy_s["bin_mask"],
        v_row_pairs=m1_row["v_pairs"], v_null_f64=bases["v_null_f64"],
        target_key=target_key, packet_id="pkt_01", site_tag="M1", cap=m1_row["cap_A_units"], cancel_tol=SMOKE_CANCEL_TOL,
    )
    # §109 #3: EXACT SAME SEED with row 0 zeroed -> rows 1..P-1 must be BIT-FOR-BIT identical (0.0 diff)!
    v_row_zero0 = m1_row["v_pairs"].clone()
    v_row_zero0[0].zero_()
    m1_null_same_seed_z0 = construct_null_delta_z(
        distogram_head=dhead, z_src=fix["zz_base"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], bin_mask=proxy_s["bin_mask"],
        v_row_pairs=v_row_zero0, v_null_f64=bases["v_null_f64"],
        target_key=target_key, packet_id="pkt_01", site_tag="M1", cap=m1_row["cap_A_units"], cancel_tol=SMOKE_CANCEL_TOL,
    )
    _require(m1_null_same_seed_z0["seed_null"] == m1_null["seed_null"], "Same-seed test seed mismatch")
    _require(float(m1_null_same_seed_z0["v_pairs"][0].abs().max().item()) == 0.0, "Zeroed row 0 not 0.0")
    null_other_rows_diff = float((m1_null_same_seed_z0["v_pairs"][1:] - m1_null["v_pairs"][1:]).abs().max().item())
    _require(
        torch.equal(m1_null_same_seed_z0["v_pairs"][1:], m1_null["v_pairs"][1:]) and null_other_rows_diff == 0.0,
        f"Zeroing row 0 perturbed subsequent rows under same seed: max_diff={null_other_rows_diff}",
    )

    m1_anti = construct_antisym_delta_z(
        distogram_head=dhead, z_src=fix["zz_base"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], bin_mask=proxy_s["bin_mask"],
        v_row_pairs=m1_row["v_pairs"], token_is_protein=tok_info["token_is_protein"],
        token_is_rna=tok_info["token_is_rna"], cancel_tol=SMOKE_CANCEL_TOL,
    )

    # §109 #3: Generic synthetic 64x256 DistogramHead dimension & block-draw check (explicitly synthetic-only!)
    g64 = torch.Generator(device="cpu").manual_seed(20261230)
    dhead_64 = DistogramHead(c_z=256, no_bins=64).eval()
    with torch.no_grad():
        dhead_64.linear.weight.copy_(torch.randn((64, 256), generator=g64, dtype=torch.float32) * 0.25)
        dhead_64.linear.bias.copy_(torch.randn((64,), generator=g64, dtype=torch.float32) * 0.05)
    dhead_64.requires_grad_(False)
    bases_64 = build_canonical_subspace_bases(dhead_64.linear.weight, expect_shape=(64, 256), expect_rank_raw=64, expect_rank_centered=63)
    z64 = torch.randn((12, 12, 256), generator=g64, dtype=torch.float32)
    u10 = [(i, 8 + (i % 4)) for i in range(8)] + [(0, 9), (1, 10)]  # 10 distinct cross pairs
    u10 = sorted(set(u10))
    rpi10 = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    v_row10 = torch.randn((len(u10), 63), generator=g64, dtype=torch.float32) @ bases_64["v_row_f32"]
    cap64 = float(torch.linalg.vector_norm(v_row10, dim=-1).max().item()) * 1.1
    n64_a = construct_null_delta_z(
        distogram_head=dhead_64, z_src=z64, u_active=u10, restraint_pair_indices=rpi10, bin_mask=proxy64["bin_mask"],
        v_row_pairs=v_row10, v_null_f64=bases_64["v_null_f64"], target_key="synth_64x256", packet_id="pkt_01",
        site_tag="M1", cap=cap64, cancel_tol=GPU_CANCEL_TOL,
    )
    v_row10_z0 = v_row10.clone(); v_row10_z0[0].zero_()
    n64_b = construct_null_delta_z(
        distogram_head=dhead_64, z_src=z64, u_active=u10, restraint_pair_indices=rpi10, bin_mask=proxy64["bin_mask"],
        v_row_pairs=v_row10_z0, v_null_f64=bases_64["v_null_f64"], target_key="synth_64x256", packet_id="pkt_01",
        site_tag="M1", cap=cap64, cancel_tol=GPU_CANCEL_TOL,
    )
    _require(torch.equal(n64_b["v_pairs"][1:], n64_a["v_pairs"][1:]), "64x256 same-seed zero-row invariance failed")

    # --- Test 4: Cycle-9 zero-edit, M2 branches, Tier A/B, live schedule/tape tamper BEFORE step 0 (§109 #1!), 6-field conf (§109 #2!) ---
    with torch.no_grad():
        ss_r1, zz_r1 = pf_blk(
            fix["s_cur_cyc9"].clone(), (fix["z_post_cyc9"] + torch.zeros_like(fix["z_post_cyc9"])),
            pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None,
        )
    _require(torch.equal(ss_r1, fix["ss_base"]) and torch.equal(zz_r1, fix["zz_base"]), "Cycle-9 zero-edit parity failed")

    rms_m2 = compute_rms_cross_f64(fix["z_post_cyc9"], tok_info["token_is_protein"], tok_info["token_is_rna"])
    m2_row_opt = optimize_row_space_delta_z(
        distogram_head=dhead, z_src=fix["z_post_cyc9"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], denom_k=pkt_res["denom_k"],
        bin_mask=proxy_s["bin_mask"], v_row_f32=bases["v_row_f32"], rms_cross=rms_m2, tau=TAU_CAP, steps=40, lr=0.1,
        enforce_legacy_1e6=True,
        parity_context={"packet_id": "pkt_01", "arm_id": "M2_PreCyc9_Row63", "site": "M2_pre_cyc9", "is_r2_repeat": False},
    )
    _require(m2_row_opt["active_vs_full_parity_v2_2"]["legacy_1e6_passed"] is True, "Unit-scale m2_row failed legacy 1e-6")
    m2_null_opt = construct_null_delta_z(
        distogram_head=dhead, z_src=fix["z_post_cyc9"], u_active=pkt_res["u_active"],
        restraint_pair_indices=pkt_res["restraint_pair_indices"], bin_mask=proxy_s["bin_mask"],
        v_row_pairs=m2_row_opt["v_pairs"], v_null_f64=bases["v_null_f64"],
        target_key=target_key, packet_id="pkt_01", site_tag="M2", cap=m2_row_opt["cap_A_units"], cancel_tol=SMOKE_CANCEL_TOL,
    )
    with torch.no_grad():
        ss_m2_row, zz_m2_row = pf_blk(
            fix["s_cur_cyc9"].clone(), m2_row_opt["z_edit"].clone(),
            pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None,
        )
        ss_m2_null, zz_m2_null = pf_blk(
            fix["s_cur_cyc9"].clone(), m2_null_opt["z_edit"].clone(),
            pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None,
        )

    ev_base = mint_branch_evidence(
        arm_id="Base_U_Replay", intervention_site="none", packet_id="NONE",
        s_inputs=fix["s_inputs"], s_trunk=fix["ss_base"], zz=fix["zz_base"],
    )
    ev_m2_row = mint_branch_evidence(
        arm_id="M2_PreCyc9_Row63", intervention_site="M2_pre_cyc9", packet_id="pkt_01",
        s_inputs=fix["s_inputs"], s_trunk=ss_m2_row, zz=zz_m2_row,
        s_cur_cyc9=fix["s_cur_cyc9"], z_post_edited=m2_row_opt["z_edit"],
    )
    bundle_base = build_strict_conditioning_bundle_v3(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=fix["s_inputs"], s_trunk=fix["ss_base"], zz=fix["zz_base"], base_s_trunk=fix["ss_base"],
        arm_id="Base_U_Replay", intervention_site="none", packet_id="NONE",
        target_key=target_key, msa_tape_sha=msa_tape_sha, model_params_sha=model_params_sha,
        code_version_sha=code_sha, noise_schedule_sha=sched_sha,
    )
    bundle_m2_row = build_strict_conditioning_bundle_v3(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=fix["s_inputs"], s_trunk=ss_m2_row, zz=zz_m2_row, base_s_trunk=fix["ss_base"],
        arm_id="M2_PreCyc9_Row63", intervention_site="M2_pre_cyc9", packet_id="pkt_01",
        target_key=target_key, msa_tape_sha=msa_tape_sha, model_params_sha=model_params_sha,
        code_version_sha=code_sha, noise_schedule_sha=sched_sha,
        s_cur_cyc9=fix["s_cur_cyc9"], z_post_edited=m2_row_opt["z_edit"],
    )

    # §109 #1 negative tests: tampered same-length schedule & tampered eps0 MUST reject with denoiser_calls == 0!
    bad_sched_tape = dict(fix["tape"])
    bad_sched = fix["tape"]["schedule"].clone(); bad_sched[0] = bad_sched[0] * 1.01
    bad_sched_tape["schedule"] = bad_sched
    cnt_sched = [0]
    neg_results["live_schedule_same_len_tamper_pre_denoiser"] = _expect_raises(
        lambda: run_verified_clean_diffusion(
            bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"], tape=bad_sched_tape,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha, expected_tape4_sha=tape4_sha,
            tier_a_counter=TierACounter(), n_steps=fix["n_steps"], denoiser_call_counter=cnt_sched,
        ),
        "live schedule tamper",
    )
    _require(cnt_sched[0] == 0, f"Denoiser called {cnt_sched[0]} times on tampered schedule!")

    bad_noise_tape = dict(fix["tape"])
    bad_eps0 = fix["tape"]["eps0"].clone(); bad_eps0[0, 0, 0] += 1e-3
    bad_noise_tape["eps0"] = bad_eps0
    cnt_noise = [0]
    neg_results["live_tape4_eps0_tamper_pre_denoiser"] = _expect_raises(
        lambda: run_verified_clean_diffusion(
            bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"], tape=bad_noise_tape,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha, expected_tape4_sha=tape4_sha,
            tier_a_counter=TierACounter(), n_steps=fix["n_steps"], denoiser_call_counter=cnt_noise,
        ),
        "live tape4 tamper",
    )
    _require(cnt_noise[0] == 0, f"Denoiser called {cnt_noise[0]} times on tampered tape4!")

    # Positive verified diffusion + full 6-field dual confidence scoring
    tier_a_counter = TierACounter()
    diff_base = run_verified_clean_diffusion(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=feat,
        live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"], tape=fix["tape"],
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha, expected_tape4_sha=tape4_sha,
        tier_a_counter=tier_a_counter, n_steps=fix["n_steps"],
    )
    diff_m2 = run_verified_clean_diffusion(
        bundle=bundle_m2_row, branch_evidence=ev_m2_row, distogram_head=dhead, diffusion_module=dmod, feat=feat,
        live_s_inputs=fix["s_inputs"], live_s_trunk=ss_m2_row, live_zz=zz_m2_row, tape=fix["tape"],
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha, expected_tape4_sha=tape4_sha,
        tier_a_counter=tier_a_counter, n_steps=fix["n_steps"],
    )

    pmask_s = torch.ones((12, 12), dtype=torch.float32)
    c_base_1 = run_verified_confidence_scoring(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, confidence_fn=ch,
        configs=fix["mock_cfgs"], feat=feat, live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"],
        x_pred_coords=diff_base["x_raw"], expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=model_params_sha, expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        tier_a_counter=tier_a_counter, pair_mask=pmask_s,
    )
    c_base_2 = run_verified_confidence_scoring(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, confidence_fn=ch,
        configs=fix["mock_cfgs"], feat=feat, live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"],
        x_pred_coords=diff_base["x_raw"], expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=model_params_sha, expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        tier_a_counter=tier_a_counter, pair_mask=pmask_s,
    )
    base_dual_audit = compare_full_confidence_tuples(c_base_1, c_base_2, tol=0.0)
    c_m2_base = run_verified_confidence_scoring(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, confidence_fn=ch,
        configs=fix["mock_cfgs"], feat=feat, live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"],
        x_pred_coords=diff_m2["x_raw"], expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=model_params_sha, expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        tier_a_counter=tier_a_counter, pair_mask=pmask_s,
    )
    c_m2_arm = run_verified_confidence_scoring(
        bundle=bundle_m2_row, branch_evidence=ev_m2_row, distogram_head=dhead, diffusion_module=dmod, confidence_fn=ch,
        configs=fix["mock_cfgs"], feat=feat, live_s_inputs=fix["s_inputs"], live_s_trunk=ss_m2_row, live_zz=zz_m2_row,
        x_pred_coords=diff_m2["x_raw"], expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=model_params_sha, expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        tier_a_counter=tier_a_counter, pair_mask=pmask_s,
    )
    _require(tier_a_counter.pre_diffusion_calls == 2 and tier_a_counter.pre_confidence_calls == 4 and tier_a_counter.total_calls == 6,
             f"Unexpected smoke Tier-A counts: {tier_a_counter.to_dict()}")

    # §109 #2 negative tests on confidence validation & full-tuple comparison:
    def _make_corrupt_summary_fn(mode: str):
        def _fn(**kw):
            sc_list, full = sample_confidence.compute_full_data_and_summary(**kw)
            sc_mod = [dict(x) for x in sc_list]
            if mode == "nan_gpde":
                sc_mod[0]["gpde"] = float("nan")
            elif mode == "missing_ptm":
                del sc_mod[1]["ptm"]
            elif mode == "short_batch":
                sc_mod = sc_mod[:1]
            return sc_mod, full
        return _fn

    for cmode, rkey in (
        ("nan_gpde", "conf_nan_non_ranking_gpde_rejected"),
        ("missing_ptm", "conf_missing_ptm_field_rejected"),
        ("short_batch", "conf_short_sample_count_rejected"),
    ):
        neg_results[rkey] = _expect_raises(
            lambda m=cmode: run_verified_confidence_scoring(
                bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, confidence_fn=ch,
                configs=fix["mock_cfgs"], feat=feat, live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"],
                x_pred_coords=diff_base["x_raw"], expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
                expected_model_params_sha=model_params_sha, expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
                tier_a_counter=TierACounter(), pair_mask=pmask_s, summary_fn=_make_corrupt_summary_fn(m),
            ),
            rkey,
        )

    c_base_gpde_shift = copy.deepcopy(c_base_2)
    c_base_gpde_shift["per_sample"][0]["gpde"] += 0.01  # ranking_score unchanged, non-ranking field shifted!
    neg_results["conf_dual_non_ranking_gpde_drift_rejected"] = _expect_raises(
        lambda: compare_full_confidence_tuples(c_base_1, c_base_gpde_shift, tol=1e-6),
        "conf dual non-ranking drift",
    )

    # Bundle v3, BranchEvidence, Tier B, inference_mode, .data tamper & selector isolation negative tests
    forged_stale_base = copy.deepcopy(bundle_m2_row)
    forged_stale_base["provenance"]["s_trunk_sha"] = sha256_tensor(fix["ss_base"])
    neg_results["m2_stale_ss_base_with_forged_tag"] = _expect_raises(
        lambda: verify_strict_conditioning_bundle_v3(
            forged_stale_base, branch_evidence=ev_m2_row, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=zz_m2_row,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        ),
        "m2 stale ss_base",
    )
    forged_other_branch = copy.deepcopy(bundle_m2_row)
    forged_other_branch["provenance"]["s_trunk_sha"] = sha256_tensor(ss_m2_null)
    neg_results["m2_other_branch_ss_with_forged_tag"] = _expect_raises(
        lambda: verify_strict_conditioning_bundle_v3(
            forged_other_branch, branch_evidence=ev_m2_row, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=ss_m2_null, live_zz=zz_m2_row,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        ),
        "m2 other branch ss",
    )
    mixed_plm = copy.deepcopy(bundle_m2_row)
    mixed_plm["tensors"]["p_lm"] = bundle_base["tensors"]["p_lm"].clone()
    mixed_plm["provenance"]["p_lm_sha"] = sha256_tensor(mixed_plm["tensors"]["p_lm"])
    neg_results["mixed_layer_stale_p_lm"] = _expect_raises(
        lambda: verify_strict_conditioning_bundle_v3(
            mixed_plm, branch_evidence=ev_m2_row, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=ss_m2_row, live_zz=zz_m2_row,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        ),
        "mixed p_lm",
    )
    bad_sd = copy.deepcopy(bundle_m2_row)
    bad_sd["provenance"]["shapes_dtypes"]["zz"]["shape"] = [-1, 12, 16]
    neg_results["shapes_dtypes_zz_tamper"] = _expect_raises(
        lambda: verify_strict_conditioning_bundle_v3(
            bad_sd, branch_evidence=ev_m2_row, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=ss_m2_row, live_zz=zz_m2_row,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
        ),
        "shapes_dtypes zz tamper",
    )
    with torch.inference_mode():
        inf_zz = fix["zz_base"].clone()
    neg_results["inference_mode_tensor_rejected"] = _expect_raises(
        lambda: mint_branch_evidence(
            arm_id="Base_U_Replay", intervention_site="none", packet_id="NONE",
            s_inputs=fix["s_inputs"], s_trunk=fix["ss_base"], zz=inf_zz,
        ),
        "inference_mode tensor",
    )
    bundle_mut = copy.deepcopy(bundle_base)
    neg_results["tier_b_mid_trajectory_inplace_mutation"] = _expect_raises(
        lambda: run_verified_clean_diffusion(
            bundle=bundle_mut, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=feat,
            live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"], tape=fix["tape"],
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha, expected_tape4_sha=tape4_sha,
            tier_a_counter=TierACounter(), n_steps=fix["n_steps"],
            mid_step_hook=lambda si, h: h.tensors["pair_z"].add_(1e-3) if si == 1 else None,
        ),
        "tier_b mid inplace",
    )
    h_rebind = verify_strict_conditioning_bundle_v3(
        bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=feat,
        live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"],
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
    )
    neg_results["tier_b_object_rebind_rejected"] = _expect_raises(
        lambda: h_rebind.assert_step_guard(
            s_inputs=h_rebind.tensors["s_inputs"], s_trunk=h_rebind.tensors["s_trunk"],
            pair_z=h_rebind.tensors["pair_z"].clone(), p_lm=h_rebind.tensors["p_lm"], c_l=h_rebind.tensors["c_l"],
        ),
        "tier_b rebind",
    )
    bundle_raw = copy.deepcopy(bundle_base)
    h_raw = verify_strict_conditioning_bundle_v3(
        bundle_raw, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=feat,
        live_s_inputs=fix["s_inputs"], live_s_trunk=fix["ss_base"], live_zz=fix["zz_base"],
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha, expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=sched_sha,
    )
    h_raw.tensors["pair_z"].data.add_(1e-3)
    neg_results["post_trajectory_sha_catches_raw_data_tamper"] = _expect_raises(
        lambda: h_raw.assert_post_trajectory_hashes(), "post sha .data tamper"
    )
    neg_results["unverified_handle_rejected_before_denoiser"] = _expect_raises(
        lambda: run_verified_denoiser_step(
            handle=None, diffusion_module=dmod, feat=feat,  # type: ignore[arg-type]
            x_noisy=fix["tape"]["eps0"], t_hat=torch.tensor([8.0, 8.0], dtype=torch.float32),
        ),
        "unverified handle",
    )

    sel_iso = select_primary_and_diagnostic_indices(
        fixed_base_top1_idx=0, primary_source_tag="base_u_fixed_top1",
        base_trunk_scores=[0.80, 0.20], arm_trunk_scores=[0.10, 0.95], huber_losses=[10.0, 1.0],
    )
    neg_results["selector_non_base_source_rejected"] = _expect_raises(
        lambda: select_primary_and_diagnostic_indices(
            fixed_base_top1_idx=1, primary_source_tag="arm_trunk_top1",
            base_trunk_scores=[0.80, 0.20], arm_trunk_scores=[0.10, 0.95],
        ),
        "selector non-base",
    )

    # --- Test 5: Geometry strict <1.5 boundary, pair swap, and proper Kabsch ---
    xyz_a = np.array([[0, 0, 0], [1.2, 0, 0], [0, 1.2, 0], [0, 0, 1.5], [10, 0, 0], [11.5, 0, 0]], dtype=np.float64)
    is_p_g = np.array([True, True, True, True, False, True])
    is_r_g = np.array([False, False, False, False, True, False])
    asym_g = np.array([0, 0, 1, 0, 2, 0], dtype=np.int64)
    res_g = np.array([1, 2, 1, 5, 1, 9], dtype=np.int64)
    an_g = ["CA", "CA", "CA", "CA", "C1'", "CA"]
    sn_a = same_type_nonlocal_pair_set(xyz_a, is_p_g, is_r_g, asym_g, res_g, atom_names=an_g, cutoff=1.5)
    pr_a = cross_type_pr_pair_set(xyz_a, is_p_g, is_r_g, cutoff=1.5)
    _require(sn_a == {(0, 2)} and pr_a == set(), "Strict <1.5 initial boundary failed")
    xyz_b = xyz_a.copy(); xyz_b[2] = [0.0, 5.0, 0.0]; xyz_b[3] = [0.0, 0.0, 1.4999]; xyz_b[5] = [11.4999, 0.0, 0.0]
    cc_diff = compute_close_contact_diffs(
        x_arm_np=xyz_b, base_sn_set=sn_a, base_pr_set=pr_a, is_p=is_p_g, is_r=is_r_g, asym_a=asym_g, res_a=res_g, atom_names=an_g, cutoff=1.5,
    )
    _require(cc_diff == {"total_sn": 1, "added_sn": 1, "removed_sn": 1, "pr_lt15_total": 1, "pr_lt15_added": 1, "pr_lt15_removed": 0}, "cc_diff mismatch")

    chiral_pts = np.array([[0, 0, 0], [3.8, 0, 0], [4.5, 3.2, 0], [2.0, 2.5, 3.5], [-1.0, 4.0, 1.8]], dtype=np.float64)
    theta = 0.73
    R_prop = np.array([[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1]], dtype=np.float64)
    rmsd_rigid = kabsch_rmsd_proper_f64(chiral_pts @ R_prop.T + np.array([12.3, -4.5, 7.8]), chiral_pts)
    rmsd_mirror = kabsch_rmsd_proper_f64(-chiral_pts, chiral_pts)
    _require(rmsd_rigid <= 1e-12 and rmsd_mirror > 0.5, "Kabsch rigid/mirror check failed")

    # --- Test 6: 20-Slot Gates (incl exact-20 with R2 flag!), Disk Round-Trip Re-Aggregation & Exclusive 0444 Publishing (§109 #4 & #5!) ---
    def _make_base_slots(loss_by_pkt: Mapping[str, float]) -> List[Dict[str, Any]]:
        return [
            {
                "packet_id": pid, "sample_idx": si, "is_r2_repeat": False,
                "loss_raw": float(loss_by_pkt[pid]), "sat_count": 1,
                "loss_rep_raw": float(loss_by_pkt[pid]) * 0.95, "sat_rep_count": 1,
                "base_total_sn": 0, "base_pr_lt15_total": 0,
            }
            for pid in SELECTED_9N9C_OIDS for si in range(5)
        ]

    def _make_arm_slots(loss_by_pkt: Mapping[str, float], rmsd_val: float = 1.0) -> List[Dict[str, Any]]:
        return [
            {
                "packet_id": pid, "sample_idx": si, "is_r2_repeat": False,
                "loss_raw": float(loss_by_pkt[pid]), "sat_count": 2,
                "loss_rep_raw": float(loss_by_pkt[pid]) * 0.95, "sat_rep_count": 2,
                "chain_mean_rmsd": float(rmsd_val), "chain_max_rmsd": float(rmsd_val),
                "per_chain_rmsd": {"0": float(rmsd_val), "1": float(rmsd_val), "2": float(rmsd_val)},
                "total_sn": 0, "added_sn": 0, "removed_sn": 0,
                "pr_lt15_total": 0, "pr_lt15_added": 0, "pr_lt15_removed": 0,
            }
            for pid in SELECTED_9N9C_OIDS for si in range(5)
        ]

    tech_ok = {"R1_zero_edit_replay": True, "R2_pkt01_repeatability": True, "R3_finite_bundles_and_entry_cancel": True}
    base_map = {"pkt_01": 10.0, "pkt_03": 10.0, "pkt_04": 10.0, "pkt_06": 10.0}
    m1_pass_map = {"pkt_01": 7.0, "pkt_03": 7.0, "pkt_04": 7.5, "pkt_06": 7.5}
    null_map = {"pkt_01": 9.0, "pkt_03": 9.0, "pkt_04": 9.0, "pkt_06": 7.0}
    anti_map = {"pkt_01": 9.0, "pkt_03": 9.0, "pkt_04": 7.0, "pkt_06": 9.0}

    slots_pass = {
        "Base_U_Replay": _make_base_slots(base_map),
        "M1_Row63": _make_arm_slots(m1_pass_map, 1.2),
        "M1_Null192": _make_arm_slots(null_map, 1.2),
        "M1_Antisym": _make_arm_slots(anti_map, 1.2),
        "M2_PreCyc9_Row63": _make_arm_slots(base_map, 1.2),
        "M2_PreCyc9_Null192": _make_arm_slots(base_map, 1.2),
    }
    g_m1_pass = evaluate_stage1b_gates(arm_slots=slots_pass, tech_gates=tech_ok)
    _require(g_m1_pass["site_M1_pass"] is True and g_m1_pass["site_M2_pass"] is False, "M1 diff-subsets pass failed")

    # Cross-site mixing rejected
    g_no_mix = evaluate_stage1b_gates(
        arm_slots={
            "Base_U_Replay": _make_base_slots(base_map),
            "M1_Row63": _make_arm_slots({k: 5.0 for k in SELECTED_9N9C_OIDS}, 3.2),
            "M1_Null192": _make_arm_slots(base_map, 1.0),
            "M1_Antisym": _make_arm_slots(base_map, 1.0),
            "M2_PreCyc9_Row63": _make_arm_slots({k: 9.5 for k in SELECTED_9N9C_OIDS}, 0.8),
            "M2_PreCyc9_Null192": _make_arm_slots(base_map, 0.8),
        },
        tech_gates=tech_ok,
    )
    _require(not g_no_mix["pilot_blind_pass"], "Cross-site mixing not rejected")

    # §109 #4: Exact 20 slots with ONE slot flagged `is_r2_repeat=True` MUST be rejected by R2 guard (not length!)
    bad_20_with_r2 = copy.deepcopy(slots_pass)
    bad_20_with_r2["M1_Row63"][0]["is_r2_repeat"] = True
    neg_results["gate_exact_20_slots_with_r2_flag_rejected"] = _expect_raises(
        lambda: evaluate_stage1b_gates(arm_slots=bad_20_with_r2, tech_gates=tech_ok),
        "exact 20 slots with r2 flag",
    )
    bad_miss = copy.deepcopy(slots_pass); bad_miss["M1_Row63"] = bad_miss["M1_Row63"][:-1]
    neg_results["gate_missing_slot_19_rejected"] = _expect_raises(
        lambda: evaluate_stage1b_gates(arm_slots=bad_miss, tech_gates=tech_ok), "missing 19"
    )
    bad_dup = copy.deepcopy(slots_pass); bad_dup["M1_Row63"][-1] = dict(bad_dup["M1_Row63"][0])
    neg_results["gate_duplicate_slot_rejected"] = _expect_raises(
        lambda: evaluate_stage1b_gates(arm_slots=bad_dup, tech_gates=tech_ok), "dup slot"
    )
    bad_nan = copy.deepcopy(slots_pass); bad_nan["M1_Row63"][0]["loss_raw"] = float("nan")
    neg_results["gate_nan_loss_rejected"] = _expect_raises(
        lambda: evaluate_stage1b_gates(arm_slots=bad_nan, tech_gates=tech_ok), "nan loss"
    )
    zero_base = copy.deepcopy(slots_pass); zero_base["Base_U_Replay"] = _make_base_slots({k: 0.0 for k in SELECTED_9N9C_OIDS})
    g_zero_denom = evaluate_stage1b_gates(arm_slots=zero_base, tech_gates=tech_ok)
    _require(g_zero_denom["status"] == "INVALID_OR_ZERO_DENOM" and not g_zero_denom["pilot_blind_pass"], "zero denom failed")

    # §109 #4 & #5: Full mini lock JSON disk round-trip re-aggregation + atomic exclusive 0444 publish & failure rollback!
    ok_ga = {
        "tier_a_verified": True, "tier_b_object_identity_checks_passed": 3, "tier_b_version_counter_checks_passed": 3,
        "post_trajectory_sha256_recheck_passed": True, "live_schedule_pre_and_post_verified": True, "live_tape4_pre_and_post_verified": True,
    }
    ok_cf = {"all_6_fields_finite": True, "post_score_sha256_recheck_passed": True, "per_sample": c_base_1["per_sample"], "ranking_scores": c_base_1["ranking_scores"]}
    def _make_ok_parity_v2_2(pid: str, arm_id: str, site: str, is_r2: bool) -> Dict[str, Any]:
        rec = copy.deepcopy(m1_row["active_vs_full_parity_v2_2"])
        rec["context"] = {"packet_id": pid, "arm_id": arm_id, "site": site, "is_r2_repeat": is_r2}
        return rec

    synth_packets_blk: Dict[str, Any] = {}
    for pid in SELECTED_9N9C_OIDS:
        synth_packets_blk[pid] = {"opaque_id": pid, "arms": {}}
        for arm in STAGE1B_ARMS:
            p_rows = [r for r in slots_pass[arm] if r["packet_id"] == pid]
            exp_site = "M1_post_trunk" if arm.startswith("M1") else "M2_pre_cyc9"
            synth_packets_blk[pid]["arms"][arm] = {
                "guard_audit": ok_ga,
                "conf_base_trunk": ok_cf,
                "conf_arm_trunk": ok_cf,
                "l2_conditioning_diffs_vs_base": {"c_l": {"max_abs_diff": 0.0}},
                "l1_opt_and_injection": (
                    {"entry_cancel_passed": True}
                    if arm in ("M1_Null192", "M1_Antisym", "M2_PreCyc9_Null192")
                    else {"active_vs_full_parity_v2_2": _make_ok_parity_v2_2(pid, arm, exp_site, False)}
                ),
                "samples": p_rows,
            }
    synth_lock = {
        "tier_a_counter": {"pre_diffusion_tier_a_calls": 22, "pre_confidence_tier_a_calls": 44, "total_tier_a_calls": 66},
        "gate_r1_replay": {"cyc9_zero_edit_ss_max_abs_diff": 0.0, "cyc9_zero_edit_zz_max_abs_diff": 0.0, "base_u_raw_repro_max_abs_diff": 0.0},
        "gate_r2_repeatability": {
            "packet_id": R2_REPEAT_OID, "arm_id": "M1_Row63", "excluded_from_summary_slots": True, "passed": True,
            "guard_audit": ok_ga,
            "first_run": {
                "active_vs_full_parity_v2_2": copy.deepcopy(synth_packets_blk[R2_REPEAT_OID]["arms"]["M1_Row63"]["l1_opt_and_injection"]["active_vs_full_parity_v2_2"]),
                "conf_base_trunk": ok_cf, "conf_arm_trunk": ok_cf,
            },
            "repeat_run": {
                "active_vs_full_parity_v2_2": _make_ok_parity_v2_2(R2_REPEAT_OID, "M1_Row63", "M1_post_trunk", True),
                "conf_base_trunk": ok_cf, "conf_arm_trunk": ok_cf,
            },
        },
        "base_u_replay": {
            "bundle_provenance": bundle_base["provenance"],
            "samples_20_slots": slots_pass["Base_U_Replay"],
            "guard_audit": ok_ga,
            "dual_conf_6field_audit": base_dual_audit,
            "conf_base_call1": ok_cf,
            "conf_base_call2": ok_cf,
        },
        "packets": synth_packets_blk,
        "gate_evaluation": g_m1_pass,
    }
    # Test dynamic R3 catches failed entry_cancel, failed parity boolean, tampered raw numerical scalar with passed=True,
    # tampered R2 repeat parity, AND tampered R2 first-run copy!
    bad_r3_lock = copy.deepcopy(synth_lock)
    bad_r3_lock["packets"]["pkt_01"]["arms"]["M1_Null192"]["l1_opt_and_injection"]["entry_cancel_passed"] = False
    bad_r3_re = reaggregate_gates_from_lock_dict(bad_r3_lock, expected_n_steps=3)
    _require(bad_r3_re["r3_audit"]["passed"] is False and bad_r3_re["gate_evaluation"]["pilot_blind_pass"] is False,
             "Dynamic R3 did not catch failed entry_cancel control!")
    bad_r3_p = copy.deepcopy(synth_lock)
    bad_r3_p["packets"]["pkt_01"]["arms"]["M1_Row63"]["l1_opt_and_injection"]["active_vs_full_parity_v2_2"]["passed"] = False
    bad_r3_p_re = reaggregate_gates_from_lock_dict(bad_r3_p, expected_n_steps=3)
    _require(bad_r3_p_re["r3_audit"]["passed"] is False and bad_r3_p_re["gate_evaluation"]["pilot_blind_pass"] is False,
             "Dynamic R3 did not catch failed parity v2.2 boolean!")
    bad_r3_num = copy.deepcopy(synth_lock)
    bad_r3_num["packets"]["pkt_03"]["arms"]["M2_PreCyc9_Row63"]["l1_opt_and_injection"]["active_vs_full_parity_v2_2"]["max_local_ratio"]["act_minus_full"] = 1.05
    bad_r3_num_re = reaggregate_gates_from_lock_dict(bad_r3_num, expected_n_steps=3)
    _require(bad_r3_num_re["r3_audit"]["passed"] is False and bad_r3_num_re["gate_evaluation"]["pilot_blind_pass"] is False,
             "Dynamic R3 did not catch tampered raw parity scalar with passed=True!")
    bad_r3_r2p = copy.deepcopy(synth_lock)
    bad_r3_r2p["gate_r2_repeatability"]["repeat_run"]["active_vs_full_parity_v2_2"]["max_proxy_prob_err"]["act_minus_ref"] = 1.2e-4
    bad_r3_r2p_re = reaggregate_gates_from_lock_dict(bad_r3_r2p, expected_n_steps=3)
    _require(bad_r3_r2p_re["r3_audit"]["passed"] is False and bad_r3_r2p_re["gate_evaluation"]["pilot_blind_pass"] is False,
             "Dynamic R3 did not catch tampered R2 repeat parity scalar!")
    bad_r3_r2copy = copy.deepcopy(synth_lock)
    bad_r3_r2copy["gate_r2_repeatability"]["first_run"]["active_vs_full_parity_v2_2"]["max_abs_err"]["act_minus_full"] += 1e-9
    bad_r3_r2copy_re = reaggregate_gates_from_lock_dict(bad_r3_r2copy, expected_n_steps=3)
    _require(bad_r3_r2copy_re["r3_audit"]["passed"] is False and bad_r3_r2copy_re["gate_evaluation"]["pilot_blind_pass"] is False,
             "Dynamic R3 did not catch R2 first_run parity copy divergence!")

    with tempfile.TemporaryDirectory(prefix="c2c_s1b_v2_pub_") as tmpd:
        pub_ok_dir = Path(tmpd) / "pub_ok"
        pub_res = publish_exclusive_artifacts_0444(
            pub_ok_dir,
            {"synth_lock.json": lambda p: p.write_text(strict_json_dumps(synth_lock))},
        )
        # Verify existing directory rejected (normalize ephemeral temp prefix for cross-process byte determinism!)
        neg_results["publish_existing_dir_rejected"] = _expect_raises(
            lambda: publish_exclusive_artifacts_0444(pub_ok_dir, {"a.txt": lambda p: p.write_text("x")}),
            "publish existing dir",
        ).replace(str(tmpd), "<TMPDIR>")
        # Reload from 0444 disk file and re-aggregate!
        reloaded_lock = json.loads((pub_ok_dir / "synth_lock.json").read_text())
        reagg = reaggregate_gates_from_lock_dict(reloaded_lock, expected_n_steps=3)
        _require(reagg["r3_audit"]["passed"] is True, f"Round-trip R3 failed: {reagg['r3_audit']}")
        _require(reagg["gate_evaluation"] == g_m1_pass, "Disk round-trip re-aggregation diverged from in-memory gate_evaluation!")

        # Test failed publish rolls back partial artifacts & leaves explicit RUN_FAILED.json (0444)!
        pub_fail_dir = Path(tmpd) / "pub_fail"
        def _boom(p: Path) -> None:
            raise RuntimeError("simulated_mid_publish_failure")
        neg_results["publish_failure_rolls_back_with_marker"] = _expect_raises(
            lambda: publish_exclusive_artifacts_0444(
                pub_fail_dir,
                {"ok_first.json": lambda p: p.write_text("{}\n"), "boom.json": _boom},
            ),
            "publish failure rollback",
        )
        _require(
            (pub_fail_dir / "RUN_FAILED.json").exists()
            and not (pub_fail_dir / "ok_first.json").exists()
            and not (pub_fail_dir / "PUBLISH_MANIFEST.json").exists()
            and stat.S_IMODE((pub_fail_dir / "RUN_FAILED.json").stat().st_mode) == 0o444,
            "Failure rollback did not clean partial outputs or freeze RUN_FAILED.json",
        )
        # §115 #1: Real commit_0444() with 3 staged files under PERSISTENT os.chmod failure on PUBLISH_MANIFEST.json!
        from unittest.mock import patch as _mock_patch
        pub_mfail_dir = Path(tmpd) / "pub_manifest_fail"
        real_chmod = os.chmod
        def _chmod_fail_manifest(path_arg, mode_arg, *a, **kw):
            if Path(path_arg).name == "PUBLISH_MANIFEST.json":
                raise OSError("simulated_persistent_manifest_chmod_failure")
            return real_chmod(path_arg, mode_arg, *a, **kw)
        def _sim_real_commit_manifest_fail() -> None:
            with _mock_patch("os.chmod", side_effect=_chmod_fail_manifest):
                with ExclusiveRunPublisher(pub_mfail_dir) as pub_m:
                    pub_m.stage_file("stage1b_9N9C_u_raw_coords.pt", lambda p: p.write_text("c1\n"))
                    pub_m.stage_file("r2_repeat_excluded_coords.pt", lambda p: p.write_text("c2\n"))
                    pub_m.stage_file("stage1b_9N9C_u_blind_lock.json", lambda p: p.write_text("{}\n"))
                    pub_m.commit_0444()
        neg_results["publish_real_commit_persistent_manifest_chmod_failure"] = _expect_raises(
            _sim_real_commit_manifest_fail, "real commit persistent manifest chmod failure"
        )
        mfail_entries = sorted(p.name for p in pub_mfail_dir.iterdir())
        _require(
            mfail_entries == ["RUN_FAILED.json"]
            and stat.S_IMODE((pub_mfail_dir / "RUN_FAILED.json").stat().st_mode) == 0o444,
            f"Persistent manifest chmod rollback left unexpected entries: {mfail_entries}",
        )

        # §119 + §115 #2: 2-row separated worst-abs (pair 0 bin 0), worst-local-ratio (pair 0 bin 1, local_lim=5e-5),
        # and worst-floored-norm (pair 1 bin 0) parity exceedance persisted into 0444 RUN_FAILED.json with context!
        pub_pfail_dir = Path(tmpd) / "pub_parity_fail"
        u_sep = [(0, 1), (0, 2)]
        ii_sep, jj_sep = torch.tensor([0, 0]), torch.tensor([1, 2])
        z_sep = torch.zeros((4, 4, 4), dtype=torch.float32)
        # Pair 0: R=(96, 0, 0, 0) -> bin 0 delta=2^-13=1.2207e-4 (WORST ABS, passes local 2.44e-4 & norm 1.27e-6),
        #                            bin 1 delta=2^-14=6.1035e-5 (WORST LOCAL RATIO=1.2207 > 1.0, FAILS local!)
        # Pair 1: R=(1, 0, 0, 0)  -> bin 0 delta=2^-16=1.5259e-5 (WORST NORM=1.5259e-5 > 1e-5, FAILS norm!)
        v_sep = torch.tensor([[48.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]], dtype=torch.float32)
        dz_sep = torch.zeros_like(z_sep)
        dz_sep[ii_sep, jj_sep] = v_sep; dz_sep[jj_sep, ii_sep] = v_sep
        z_ed_sep = z_sep + dz_sep
        x_ij_sep = z_sep[ii_sep, jj_sep] + v_sep
        x_ji_sep = z_sep[jj_sep, ii_sep] + v_sep
        with torch.no_grad():
            la_sep = dh_b.linear(x_ij_sep) + dh_b.linear(x_ji_sep)
            lf_sep = dh_b(z_ed_sep)
        la_sep_mod = la_sep.clone()
        la_sep_mod[0, 0] = float(la_sep_mod[0, 0].item()) + 2.0**-13
        la_sep_mod[0, 1] = float(la_sep_mod[0, 1].item()) + 2.0**-14
        la_sep_mod[1, 0] = float(la_sep_mod[1, 0].item()) + 2.0**-16
        sep_ctx = {"packet_id": "pkt_01", "arm_id": "M2_PreCyc9_Row63", "site": "M2_pre_cyc9", "is_r2_repeat": False}
        def _sim_parity_fail_publish() -> None:
            with ExclusiveRunPublisher(pub_pfail_dir):
                verify_active_vs_full_distogram_parity(
                    distogram_head=dh_b, dz=dz_sep, z_edit=z_ed_sep, u_active=u_sep,
                    x_ij_act=x_ij_sep, x_ji_act=x_ji_sep, logits_act=la_sep_mod, full_logits_edit=lf_sep, bin_mask=bm_b,
                    parity_context=sep_ctx,
                )
        neg_results["parity_2row_separated_abs_norm_local_persisted"] = _expect_raises(
            _sim_parity_fail_publish, "2-row separated abs/norm/local parity failure"
        )
        pfail_entries = sorted(p.name for p in pub_pfail_dir.iterdir())
        _require(pfail_entries == ["RUN_FAILED.json"], f"Unexpected entries in parity fail dir: {pfail_entries}")
        pfail_doc = json.loads((pub_pfail_dir / "RUN_FAILED.json").read_text())
        nfs = pfail_doc.get("numerical_failure_summary")
        _require(isinstance(nfs, Mapping), "RUN_FAILED.json missing numerical_failure_summary")
        for req_k in (
            "parity_schema", "context", "passed", "floored_norm_bound_passed", "abs_cap_bound_passed",
            "local_spacing_bound_passed", "proxy_prob_bound_passed", "legacy_1e6_passed",
            "v2_1_abs_5e5_passed", "v2_1_full_passed", "max_abs_err", "max_floored_norm_err",
            "max_local_ratio", "max_proxy_prob_err", "max_centered_err",
            "worst_abs_location", "worst_floored_norm_location", "worst_local_ratio_location",
            "worst_proxy_prob_location", "centered_act_vs_full_max_abs_diff", "proxy_prob_act_vs_full_max_abs_diff",
        ):
            _require(req_k in nfs, f"numerical_failure_summary missing {req_k}")
        _require(
            nfs["context"] == sep_ctx
            and nfs["abs_cap_bound_passed"] is True
            and nfs["floored_norm_bound_passed"] is False
            and nfs["local_spacing_bound_passed"] is False
            and nfs["proxy_prob_bound_passed"] is True
            and nfs["v2_1_abs_5e5_passed"] is False
            and nfs["legacy_1e6_passed"] is False
            and nfs["worst_abs_location"]["act_minus_full"]["pair_idx"] == 0
            and nfs["worst_abs_location"]["act_minus_full"]["bin_idx"] == 0
            and nfs["worst_local_ratio_location"]["act_minus_full"]["pair_idx"] == 0
            and nfs["worst_local_ratio_location"]["act_minus_full"]["bin_idx"] == 1
            and nfs["worst_floored_norm_location"]["act_minus_full"]["pair_idx"] == 1
            and nfs["worst_floored_norm_location"]["act_minus_full"]["bin_idx"] == 0,
            f"Separated worst-abs vs worst-local vs worst-norm check failed: {nfs}",
        )
        separated_fail_audit = {
            "run_failed_entries": pfail_entries,
            "context": nfs["context"],
            "abs_cap_bound_passed": nfs["abs_cap_bound_passed"],
            "floored_norm_bound_passed": nfs["floored_norm_bound_passed"],
            "local_spacing_bound_passed": nfs["local_spacing_bound_passed"],
            "proxy_prob_bound_passed": nfs["proxy_prob_bound_passed"],
            "v2_1_abs_5e5_passed": nfs["v2_1_abs_5e5_passed"],
            "legacy_1e6_passed": nfs["legacy_1e6_passed"],
            "worst_abs_pair_bin": [nfs["worst_abs_location"]["act_minus_full"]["pair_idx"], nfs["worst_abs_location"]["act_minus_full"]["bin_idx"]],
            "worst_local_pair_bin": [nfs["worst_local_ratio_location"]["act_minus_full"]["pair_idx"], nfs["worst_local_ratio_location"]["act_minus_full"]["bin_idx"]],
            "worst_norm_pair_bin": [nfs["worst_floored_norm_location"]["act_minus_full"]["pair_idx"], nfs["worst_floored_norm_location"]["act_minus_full"]["bin_idx"]],
            "max_proxy_prob_err": nfs["max_proxy_prob_err"],
            "centered_act_vs_full_max_abs_diff": nfs["centered_act_vs_full_max_abs_diff"],
        }
        # Make temp dirs writable for TemporaryDirectory cleanup
        for dp in (pub_ok_dir, pub_fail_dir, pub_mfail_dir, pub_pfail_dir):
            for fch in dp.iterdir():
                os.chmod(str(fch), 0o600)

    report = {
        "schema": "phase5_card2c_stage1b_cpu_smoke_v5",
        "runner_sha256": code_sha,
        "uid": int(os.getuid()),
        "cuda_available": bool(torch.cuda.is_available()),
        "runtime_versions": collect_runtime_versions(),
        "smoke_scope_guarantees": {
            "real_checkpoint_loaded": False,
            "real_target_or_packets_read": False,
            "historical_locks_or_coords_read": False,
            "sealed_paths_referenced_or_probed": False,
            "gpu_used": False,
        },
        "planned_real_gpu_tier_a_budget": {
            "pre_diffusion_trajectories": 22,
            "pre_confidence_scoring_calls": 44,
            "total_tier_a_calls": 66,
        },
        "unexecuted_real_paths": [
            "real_protenix_v2_pt_collision_checked_load_and_sha_check",
            "real_9N9C_featurize_phase5_target_and_anchor_sha_checks",
            "real_9N9C_c10_trunk_and_48_block_cycle9_gpu_execution",
            "real_200_step_gpu_diffusion_and_6d74c0ac_Base_U_raw_replay_comparison",
            "real_9N9C_blind_packets_json_loading_and_pkt_01_03_04_06_r2_gpu_repeatability",
            "real_protenix_v2_confidence_head_gpu_scoring_44_calls",
        ],
        "tests": {
            "test1_atom_to_token_and_zero_denom_json": {
                "passed": True,
                "token_counts": {k: tok_info[k] for k in ("n_tokens", "n_atoms", "n_prot_tokens", "n_rna_tokens", "n_other_tokens", "n_cross_directed_pairs")},
                "zero_denom_diff_json_safe": zero_diff_m,
            },
            "test2_distogram_proxy_and_copy_swap": {
                "passed": True,
                "proxy64_selected_range": [proxy64["selected_indices"][0], proxy64["selected_indices"][-1]],
                "proxy64_last_center_A": proxy64["last_selected_center_A"],
                "s_agg_copy_swap_max_abs_diff": copy_swap_diff,
            },
            "test3_bases_block_null_and_64x256_synthetic": {
                "passed": True,
                "row_cw_counterexample_nonzero_bin_mean": ce_bin_mean,
                "synth_8x16_basis_shas": {
                    "v_row_f64_sha256": bases["v_row_f64_sha256"],
                    "v_row_f32_sha256": bases["v_row_f32_sha256"],
                    "v_null_f64_sha256": bases["v_null_f64_sha256"],
                    "v_null_f32_sha256": bases["v_null_f32_sha256"],
                },
                "m1_row_loss_init": m1_row["loss_opt_init"],
                "m1_row_loss_final": m1_row["loss_opt_final"],
                "m1_row_unit_scale_legacy_1e6_passed": m1_row["active_vs_full_parity_v2_2"]["legacy_1e6_passed"],
                "m1_cap_unit_scale_legacy_1e6_passed": m1_cap["active_vs_full_parity_v2_2"]["legacy_1e6_passed"],
                "m2_row_unit_scale_legacy_1e6_passed": m2_row_opt["active_vs_full_parity_v2_2"]["legacy_1e6_passed"],
                "parity_v2_2_separated_failure_persisted_audit": separated_fail_audit,
                "parity_v2_2_cases": {
                    "small_mag_0p05": {
                        "passed": p_small["passed"], "legacy_1e6_passed": p_small["legacy_1e6_passed"],
                        "v2_1_full_passed": p_small["v2_1_full_passed"],
                        "max_abs_err": p_small["max_abs_err"], "max_floored_norm_err": p_small["max_floored_norm_err"],
                        "max_local_ratio": p_small["max_local_ratio"], "max_proxy_prob_err": p_small["max_proxy_prob_err"],
                    },
                    "large_4096_vs_10_rows": {
                        "passed": p_large_4096["passed"], "legacy_1e6_passed": p_large_4096["legacy_1e6_passed"],
                        "v2_1_full_passed": p_large_4096["v2_1_full_passed"],
                        "max_abs_err": p_large_4096["max_abs_err"], "max_floored_norm_err": p_large_4096["max_floored_norm_err"],
                        "max_local_ratio": p_large_4096["max_local_ratio"], "max_proxy_prob_err": p_large_4096["max_proxy_prob_err"],
                        "centered_max_abs_diff": p_large_4096["centered_act_vs_full_max_abs_diff"],
                    },
                    "near_cancellation": {
                        "passed": p_near_cancel["passed"], "legacy_1e6_passed": p_near_cancel["legacy_1e6_passed"],
                        "v2_1_full_passed": p_near_cancel["v2_1_full_passed"],
                        "max_abs_err": p_near_cancel["max_abs_err"], "max_floored_norm_err": p_near_cancel["max_floored_norm_err"],
                        "max_local_ratio": p_near_cancel["max_local_ratio"], "max_proxy_prob_err": p_near_cancel["max_proxy_prob_err"],
                    },
                    "high_mag_R92_9ulp_passes_v2_2_fails_v2_1": {
                        "passed": p_high_mag_92["passed"], "v2_1_abs_5e5_passed": p_high_mag_92["v2_1_abs_5e5_passed"],
                        "v2_1_full_passed": p_high_mag_92["v2_1_full_passed"], "legacy_1e6_passed": p_high_mag_92["legacy_1e6_passed"],
                        "max_abs_err": p_high_mag_92["max_abs_err"], "max_floored_norm_err": p_high_mag_92["max_floored_norm_err"],
                        "max_local_ratio": p_high_mag_92["max_local_ratio"], "max_proxy_prob_err": p_high_mag_92["max_proxy_prob_err"],
                    },
                    "floor_R1_2m17_passes": {
                        "passed": p_floor_r1_2m17["passed"], "v2_1_full_passed": p_floor_r1_2m17["v2_1_full_passed"],
                        "legacy_1e6_passed": p_floor_r1_2m17["legacy_1e6_passed"],
                        "max_local_ratio": p_floor_r1_2m17["max_local_ratio"],
                    },
                    "exact_32h_R64_passes": {
                        "passed": p_exact_32h_pass["passed"], "v2_1_abs_5e5_passed": p_exact_32h_pass["v2_1_abs_5e5_passed"],
                        "max_local_ratio": p_exact_32h_pass["max_local_ratio"],
                    },
                },
                "m1_cap_branch_n_capped": m1_cap["n_capped_pairs"],
                "m1_null_same_seed_zero_row_other_rows_max_diff": null_other_rows_diff,
                "m1_null_entry_max_dlogits_raw": m1_null["readout_at_injection"]["max_abs_dlogits_raw_full"],
                "m1_antisym_entry_max_dlogits_raw": m1_anti["readout_at_injection"]["max_abs_dlogits_raw_full"],
                "generic_synth_64x256_check": {
                    "note": "Generic synthetic Gaussian 64x256 matrix ONLY — verifies dimensional/SVD/block-draw pipeline, NOT real protenix-v2.pt parameters.",
                    "rank_raw_fp32_eps": bases_64["rank_raw_fp32_eps"],
                    "rank_centered_fp32_eps": bases_64["rank_centered_fp32_eps"],
                    "null_raw_dim": bases_64["null_raw_dim"],
                    "v_row_f32_sha256": bases_64["v_row_f32_sha256"],
                    "v_null_f32_sha256": bases_64["v_null_f32_sha256"],
                    "fp64_checks": bases_64["fp64_checks"],
                    "n_pairs": len(u10),
                    "entry_max_dlogits_raw": n64_a["readout_at_injection"]["max_abs_dlogits_raw_full"],
                    "entry_max_dlogits_centered": n64_a["readout_at_injection"]["max_abs_dlogits_centered_full"],
                    "same_seed_zero_row_other_rows_exact_equal": True,
                },
            },
            "test4_live_tape_bundle_v3_tier_ab_and_6field_conf": {
                "passed": True,
                "cycle9_zero_edit_ss_and_zz_exact_equal": True,
                "diff_base_guard_audit": diff_base["guard_audit"],
                "diff_m2_guard_audit": diff_m2["guard_audit"],
                "base_dual_6field_audit": base_dual_audit,
                "m2_base_vs_arm_ranking_scores": {
                    "conf_base_trunk": c_m2_base["ranking_scores"],
                    "conf_arm_trunk": c_m2_arm["ranking_scores"],
                },
                "tampered_schedule_denoiser_calls": cnt_sched[0],
                "tampered_tape4_denoiser_calls": cnt_noise[0],
                "smoke_tier_a_counter": tier_a_counter.to_dict(),
            },
            "test5_geometry_strict_boundary_and_proper_kabsch": {
                "passed": True,
                "close_contact_boundary_and_swap_diff": cc_diff,
                "kabsch_proper_rigid_rmsd": rmsd_rigid,
                "kabsch_mirror_reflection_rmsd": rmsd_mirror,
            },
            "test6_gates_disk_roundtrip_dynamic_r3_and_exclusive_publish": {
                "passed": True,
                "m1_diff_subsets_pass": g_m1_pass["site_M1_pass"],
                "cross_site_mixing_rejected": not g_no_mix["pilot_blind_pass"],
                "zero_base_denom_status": g_zero_denom["status"],
                "dynamic_r3_catches_failed_entry_cancel": not bad_r3_re["r3_audit"]["passed"],
                "dynamic_r3_catches_failed_parity_v2_2_bool": not bad_r3_p_re["r3_audit"]["passed"],
                "dynamic_r3_catches_tampered_parity_raw_scalar": not bad_r3_num_re["r3_audit"]["passed"],
                "dynamic_r3_catches_tampered_r2_repeat_parity": not bad_r3_r2p_re["r3_audit"]["passed"],
                "dynamic_r3_catches_tampered_r2_first_copy": not bad_r3_r2copy_re["r3_audit"]["passed"],
                "disk_json_roundtrip_reagg_exact_equal": True,
                "exclusive_publish_0444_mode_and_sha_verified": pub_res["files"]["synth_lock.json"]["mode"] == "0444",
                "publish_failure_rollback_and_marker_verified": True,
                "publish_manifest_failure_cleanup_verified": True,
                "publish_real_commit_persistent_manifest_chmod_exact_entries": mfail_entries,
            },
            "negative_cases_rejected": neg_results,
            "selector_isolation": sel_iso,
        },
        "ALL_SMOKE_TESTS_PASSED": True,
    }

    payload_bytes = strict_json_dumps(report).encode("utf-8")
    if smoke_out is not None:
        out_p = Path(smoke_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_exclusive_file_bytes(out_p, payload_bytes)
    return report


# ---------------------------------------------------------------------------
# 9. Real Single-Target 9N9C GPU Blind Execution (UNAPPROVED UNTIL STEP 1 v2 REVIEWED!)
# ---------------------------------------------------------------------------


def _load_protenix_v2_collision_checked(device: torch.device) -> SimpleNamespace:
    import ast
    from unittest.mock import patch
    from configs.configs_base import configs as base_cfg
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs
    from protenix.model.protenix import Protenix
    from protenix_card2_engine import B167, PHASE3_DIR, lock_fp32_deterministic

    base_ckpt = PROTENIX_ROOT / "checkpoint" / "protenix-v2.pt"
    base_sha = sha256_file(base_ckpt)
    _require(base_sha == EXPECTED_REAL_ANCHORS["base_ckpt_sha256"], f"Checkpoint SHA mismatch: {base_sha}")

    src = (B167 / "run_stage2_gate0_gpu.py").read_text()
    fn_ast = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "configure"][0]
    ns: Dict[str, Any] = {"copy": copy, "P3": PROTENIX_ROOT}
    exec(compile(ast.Module(body=[fn_ast], type_ignores=[]), str(B167 / "run_stage2_gate0_gpu.py"), "exec"), ns)
    cfg = ns["configure"](parse_configs, base_cfg, data_configs, inference_configs, model_configs)
    cfg.model.N_cycle = 10
    cfg.sample_diffusion.N_sample = 5
    cfg.use_template = False
    cfg.use_rna_msa = False
    cfg.use_msa = True
    cfg.msa_pair_as_unpair = True
    cfg.dump_dir = str(PHASE3_DIR / "runtime_tmp")

    def _blank(w, *a, **kw):
        with torch.no_grad():
            w.fill_(float("nan"))

    with patch("protenix.model.triangular.layers.trunc_normal_init_", _blank), patch(
        "protenix.model.modules.primitives.trunc_normal_init_", _blank
    ):
        v2 = Protenix(cfg)

    lock_fp32_deterministic()
    raw_obj = torch.load(base_ckpt, weights_only=True, map_location="cpu", mmap=True)
    _require(isinstance(raw_obj, Mapping) and "model" in raw_obj, "Unexpected checkpoint structure")
    raw_model = raw_obj["model"]
    _require(len(raw_model) == 4174, f"Expected 4174 checkpoint keys, got {len(raw_model)}")
    sd: Dict[str, torch.Tensor] = {}
    for k, val in raw_model.items():
        _require(isinstance(k, str) and k.startswith("module."), f"Unexpected non-module key: {k!r}")
        nk = k.removeprefix("module.")
        _require(nk not in sd, f"Key collision after removing 'module.': {nk}")
        sd[nk] = val
    v2.load_state_dict(sd, strict=True)
    v2.float().to(device).eval().requires_grad_(False)
    for pname, p in v2.named_parameters():
        _require(bool(torch.isfinite(p).all().item()), f"Non-finite loaded parameter: {pname}")
    del sd, raw_model, raw_obj
    return SimpleNamespace(cfg=cfg, v2=v2, base_sha=base_sha, device=device)


@torch.no_grad()
def _run_clean_c10_trunk_with_cyc9_capture(
    host: SimpleNamespace,
    feat_cpu: Mapping[str, torch.Tensor],
    target_key: str,
    msa_seed_tag: str,
) -> Dict[str, Any]:
    import m0_rna_msa_eval as m0
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device
    from protenix_card2_engine import lock_fp32_deterministic

    device = host.device
    lock_fp32_deterministic()
    seed_everything(20261227, deterministic=True)

    keep = set(
        "token_index residue_index asym_id entity_id sym_id restype token_bonds ref_pos ref_mask "
        "ref_element ref_charge ref_atom_name_chars ref_space_uid has_frame frame_atom_index "
        "atom_to_token_idx atom_to_tokatom_idx is_protein is_ligand is_dna is_rna mol_id "
        "pae_rep_atom_mask plddt_m_rep_atom_mask distogram_rep_atom_mask msa deletion_value "
        "has_deletion profile deletion_mean template_aatype template_backbone_frame_mask "
        "template_distogram template_pseudo_beta_mask template_unit_vector".split()
    )
    f = update_input_feature_dict(
        host.v2.relative_position_encoding.generate_relp(
            to_device({a: feat_cpu[a] for a in keep if a in feat_cpu}, device)
        )
    )
    n_tok = int(len(f["token_index"]))
    chunk_size = 128 if n_tok > 700 else None

    cfgm = host.v2.msa_module.msa_configs
    ms = m0.sha256_tensor(f["msa"])
    tape_msa = m0.MSADrawTape(
        len(f["msa"]), 10, f"{target_key}|{ms}|{msa_seed_tag}",
        cutoff=cfgm["test_cutoff"], lower_bound=cfgm["test_lowerb"],
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    v2 = host.v2
    s_inputs = v2.input_embedder(f, inplace_safe=False, chunk_size=chunk_size)
    s_init = v2.linear_no_bias_sinit(s_inputs)
    z_init = v2.linear_no_bias_zinit1(s_init)[..., None, :] + v2.linear_no_bias_zinit2(s_init)[..., None, :, :]
    z_init = z_init + v2.relative_position_encoding(f["relp"])
    z_init = z_init + v2.linear_no_bias_token_bond(f["token_bonds"].unsqueeze(dim=-1))

    ss = torch.zeros_like(s_init)
    zz = torch.zeros_like(z_init)
    s_cur_cyc9 = None
    z_post_cyc9 = None

    for cyc in range(10):
        z_pre = z_init + v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(zz))
        if v2.template_embedder.n_blocks > 0:
            z_pre = z_pre + v2.template_embedder(
                f, z_pre, triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        with tape_msa.intercept_cycle(cyc):
            z_post = v2.msa_module(
                f, z_pre, s_inputs, pair_mask=None, triangle_multiplicative="torch",
                triangle_attention="torch", inplace_safe=False, chunk_size=chunk_size,
            )
        s_cur = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss))
        z_cur = z_post
        if cyc == 9:
            s_cur_cyc9 = s_cur.detach().clone()
            z_post_cyc9 = z_post.detach().clone()
        for blk in v2.pairformer_stack.blocks:
            s_cur, z_cur = blk(
                s_cur, z_cur, pair_mask=None, triangle_multiplicative="torch",
                triangle_attention="torch", inplace_safe=False, chunk_size=chunk_size,
            )
        ss, zz = s_cur, z_cur

    torch.cuda.synchronize()
    trunk_s = time.perf_counter() - t0
    _require(s_cur_cyc9 is not None and z_post_cyc9 is not None, "Failed to capture Cycle-9 entry")
    _require(_finite_ok(s_inputs, s_cur_cyc9, z_post_cyc9, ss, zz), "Non-finite trunk output")
    return {
        "f": f, "chunk_size": chunk_size, "msa_tape_sha": tape_msa.tape_sha256,
        "trunk_s": float(trunk_s), "s_inputs": s_inputs, "s_cur_cyc9": s_cur_cyc9,
        "z_post_cyc9": z_post_cyc9, "ss_cyc9": ss, "zz_cyc9": zz,
    }


@torch.no_grad()
def _run_cycle9_blocks(
    v2: nn.Module,
    s_cur_cyc9: torch.Tensor,
    z_post_in: torch.Tensor,
    chunk_size: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    s_cur = s_cur_cyc9.detach().clone()
    z_cur = z_post_in.detach().clone()
    for blk in v2.pairformer_stack.blocks:
        s_cur, z_cur = blk(
            s_cur, z_cur, pair_mask=None, triangle_multiplicative="torch",
            triangle_attention="torch", inplace_safe=False, chunk_size=chunk_size,
        )
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    _require(_finite_ok(s_cur, z_cur), "Non-finite Cycle-9 block output")
    return s_cur, z_cur, float(wall_s)


def run_real_9n9c_gpu_pilot(out_dir_str: str) -> Dict[str, Any]:
    """Execute pre-locked `9N9C` set `u` blind GPU pilot (UID 65534, ZERO sealed-dir probing, atomic exclusive publish)."""
    _reject_optimized_mode()
    _require_nobody_uid()
    _require(torch.cuda.is_available(), "CUDA GPU required for real 9N9C pilot")

    out_dir = Path(out_dir_str)
    # Atomically claim exclusive new output directory BEFORE doing any compute (zero TOCTOU race!)
    with ExclusiveRunPublisher(out_dir) as publisher:
        return _run_real_9n9c_gpu_pilot_body(publisher)


def _run_real_9n9c_gpu_pilot_body(publisher: ExclusiveRunPublisher) -> Dict[str, Any]:
    from protenix_card2_engine import check_vram_guard, lock_fp32_deterministic
    from run_phase5_card1_multifam import featurize_phase5_target
    from run_phase5_card2b_stage1 import build_chunk5_noise_tape

    # Verify ONLY approved blind anchors (ZERO probing of sealed directories!)
    anchor_files = [
        ("prelock_v2_sha256", C2C / "PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_v2.md"),
        ("prelock_errata_v2_1_sha256", C2C / "PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_ERRATA_v2.1.md"),
        ("prelock_errata_v2_2_sha256", C2C / "PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_ERRATA_v2.2.md"),
        ("ops_sha256", C2B / "sparse_dist_ops.py"),
        ("local_em_ops_sha256", C2A / "local_em_ops.py"),
        ("public_summary_sha256", C2B / "stage1_public_packet_summary.json"),
        ("blind_packets_sha256", C2B / "blind_packets" / "9N9C_blind_packets.json"),
        ("stage1_9n9c_lock_sha256", C2B / "stage1_run_locked" / "9N9C" / "9N9C_blind_lock.json"),
        ("stage1c_9n9c_lock_sha256", C2B / "stage1c_tail_w160_locked" / "9N9C" / "9N9C_stage1c_lock.json"),
        ("stage1_coords_pt_sha256", C2B / "stage1_run_locked" / "9N9C" / "9N9C_u_coords.pt"),
    ]
    for k, fp in anchor_files:
        _require(fp.exists() and sha256_file(fp) == EXPECTED_REAL_ANCHORS[k], f"Anchor SHA mismatch: {k} ({fp})")

    t_total_0 = time.perf_counter()
    code_sha = sha256_file(Path(__file__))
    device = torch.device("cuda:0")
    lock_fp32_deterministic()

    host = _load_protenix_v2_collision_checked(device)
    model_params_sha = host.base_sha
    v2 = host.v2
    dhead = v2.distogram_head
    dmod = v2.diffusion_module

    # Load 9N9C from approved blind input manifests ONLY
    m_d0 = json.loads((ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json").read_text())["targets"]
    m_p5 = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())["targets"]
    rec = {**m_d0, **m_p5}["9N9C"]
    feat_cpu, atom_array, feat_info = featurize_phase5_target(rec, rna_msa_mode=None)
    _require(feat_info["unified_feature_sha256"] == EXPECTED_REAL_ANCHORS["unified_feature_sha256"], "unified_feature SHA mismatch")
    _require(int(feat_info["n_tokens"]) == EXPECTED_REAL_ANCHORS["n_tokens"], "n_tokens mismatch")
    _require(int(feat_info["n_atoms"]) == EXPECTED_REAL_ANCHORS["n_atoms"], "n_atoms mismatch")

    s1_topo_p = C2B / "stage1_run_locked" / "9N9C" / "9N9C_topology.pt"
    _require(sha256_file(s1_topo_p) == EXPECTED_REAL_ANCHORS["topology_sha256"], "topology SHA mismatch")
    s1_topo = torch.load(s1_topo_p, map_location="cpu", weights_only=True)
    for tk in ("atom_to_token_idx", "asym_id", "entity_id", "residue_index", "restype"):
        _require(torch.equal(feat_cpu[tk].cpu(), s1_topo[tk]), f"Live feat[{tk}] diverged from topology")
    _require(torch.equal(feat_cpu["is_protein"].bool().cpu(), s1_topo["is_prot_atom"]), "is_prot_atom diverged")
    _require(torch.equal(feat_cpu["is_rna"].bool().cpu(), s1_topo["is_rna_atom"]), "is_rna_atom diverged")
    atom_names = decode_atom_names(feat_cpu["ref_atom_name_chars"])
    _require(atom_names == [str(x) for x in atom_array.atom_name.tolist()] == list(s1_topo["atom_names"]), "atom_names diverged")

    tok_info = derive_token_polymer_masks(feat_cpu, n_tokens=int(feat_info["n_tokens"]))

    target_key = EXPECTED_REAL_ANCHORS["trunk_target_key"]
    msa_seed_tag = EXPECTED_REAL_ANCHORS["msa_seed_tag"]
    torch.cuda.reset_peak_memory_stats(device)
    trunk = _run_clean_c10_trunk_with_cyc9_capture(host, feat_cpu, target_key, msa_seed_tag)
    _require(trunk["msa_tape_sha"] == EXPECTED_REAL_ANCHORS["msa_tape_sha"], f"msa_tape_sha mismatch")
    vram_trunk = check_vram_guard()

    f = trunk["f"]
    s_inputs = trunk["s_inputs"]
    s_cur_cyc9 = trunk["s_cur_cyc9"]
    z_post_cyc9 = trunk["z_post_cyc9"]
    ss_base = trunk["ss_cyc9"]
    zz_base = trunk["zz_cyc9"]
    chunk_size = trunk["chunk_size"]

    noise_sched = v2.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)
    noise_schedule_sha = sha256_tensor(noise_sched)
    tape5 = build_chunk5_noise_tape(noise_sched, 5, int(feat_info["n_atoms"]), EXPECTED_REAL_ANCHORS["base_seed"], device, use_stock_tape=True)
    tape5_sha = sha256_tape4_compat(tape5)
    _require(tape5_sha == EXPECTED_REAL_ANCHORS["tape5_sha256"], f"tape5_sha mismatch: {tape5_sha}")

    proxy64 = get_distogram_proxy_bin_info(2.3125, 21.6875, 64, DISTOGRAM_UPPER_A)
    bases = build_canonical_subspace_bases(dhead.linear.weight, expect_shape=(64, 256), expect_rank_raw=64, expect_rank_centered=63)
    rms_cross_m1 = compute_rms_cross_f64(zz_base, tok_info["token_is_protein"], tok_info["token_is_rna"])
    rms_cross_m2 = compute_rms_cross_f64(z_post_cyc9, tok_info["token_is_protein"], tok_info["token_is_rna"])

    ent_tok = feat_cpu["entity_id"].numpy()
    res_tok = feat_cpu["residue_index"].numpy()
    asym_tok = feat_cpu["asym_id"].numpy()
    a2t = feat_cpu["atom_to_token_idx"].numpy()
    asym_a_np = asym_tok[a2t]
    res_a_np = res_tok[a2t]
    is_p_np = feat_cpu["is_protein"].bool().numpy()
    is_r_np = feat_cpu["is_rna"].bool().numpy()
    disto_rep_np = feat_cpu["distogram_rep_atom_mask"].numpy()
    copy_counts = {i: int(s["count"]) for i, s in enumerate(rec["sequences"])}
    chain_bb_map = build_chain_backbone_atom_indices(asym_a=asym_a_np, is_p=is_p_np, is_r=is_r_np, atom_names=atom_names)

    blind_pkts = json.loads((C2B / "blind_packets" / "9N9C_blind_packets.json").read_text())["packets"]
    pkt_resolved = {
        pid: resolve_packet_tokens_and_potentials(
            blind_pkts[pid], ent_tok=ent_tok, res_tok=res_tok, a2t=a2t, atom_names=atom_names,
            distogram_rep_atom_mask=disto_rep_np, expected_copy_counts=copy_counts, expected_n_restraints=5, expected_denom_k=5.0,
        )
        for pid in SELECTED_9N9C_OIDS
    }

    tier_a_counter = TierACounter()
    tri_kw = {"triangle_multiplicative": "torch", "triangle_attention": "torch"}

    # --- Gate R1: Cycle-9 Zero-Edit Replay (ss & zz) + Base_U_Replay ---
    ss_r1, zz_r1, cyc9_zero_s = _run_cycle9_blocks(v2, s_cur_cyc9, z_post_cyc9 + torch.zeros_like(z_post_cyc9), chunk_size)
    r1_ss_diff = float((ss_r1 - ss_base).abs().max().item())
    r1_zz_diff = float((zz_r1 - zz_base).abs().max().item())
    _require(torch.equal(ss_r1, ss_base) and torch.equal(zz_r1, zz_base), f"Gate R1 Cycle-9 zero-edit failed: ss={r1_ss_diff}, zz={r1_zz_diff}")
    del ss_r1, zz_r1

    ev_base = mint_branch_evidence(
        arm_id="Base_U_Replay", intervention_site="none", packet_id="NONE",
        s_inputs=s_inputs, s_trunk=ss_base, zz=zz_base,
    )
    bundle_base = build_strict_conditioning_bundle_v3(
        distogram_head=dhead, diffusion_module=dmod, feat=f,
        s_inputs=s_inputs, s_trunk=ss_base, zz=zz_base, base_s_trunk=ss_base,
        arm_id="Base_U_Replay", intervention_site="none", packet_id="NONE",
        target_key=target_key, msa_tape_sha=trunk["msa_tape_sha"], model_params_sha=model_params_sha,
        code_version_sha=code_sha, noise_schedule_sha=noise_schedule_sha,
    )
    res_base = run_verified_clean_diffusion(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod, feat=f,
        live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=zz_base, tape=tape5,
        expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha, expected_tape4_sha=tape5_sha,
        tier_a_counter=tier_a_counter, n_steps=200,
    )
    x_base_raw = res_base["x_raw"]
    s1_base_raw = torch.load(C2B / "stage1_run_locked" / "9N9C" / "9N9C_u_coords.pt", map_location="cpu", weights_only=True)["Base_U_raw"]
    r1_base_max_diff = float((x_base_raw - s1_base_raw).abs().max().item())
    r1_base_exact_eq = bool(torch.equal(x_base_raw, s1_base_raw))
    _require(r1_base_max_diff <= 1e-5, f"Gate R1 Base_U_Replay parity failed: {r1_base_max_diff}")

    conf_base_1 = run_verified_confidence_scoring(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod,
        confidence_fn=v2.run_confidence_head, configs=host.cfg, feat=f,
        live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=zz_base, x_pred_coords=x_base_raw,
        expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha,
        tier_a_counter=tier_a_counter, pair_mask=None, chunk_size=chunk_size, triangle_kwargs=tri_kw,
    )
    conf_base_2 = run_verified_confidence_scoring(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod,
        confidence_fn=v2.run_confidence_head, configs=host.cfg, feat=f,
        live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=zz_base, x_pred_coords=x_base_raw,
        expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha,
        tier_a_counter=tier_a_counter, pair_mask=None, chunk_size=chunk_size, triangle_kwargs=tri_kw,
    )
    base_dual_conf_audit = compare_full_confidence_tuples(conf_base_1, conf_base_2, tol=1e-6)

    base_sn_sets = [
        same_type_nonlocal_pair_set(x_base_raw[si].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, atom_names=atom_names, cutoff=CLOSE_CONTACT_CUTOFF_A)
        for si in range(5)
    ]
    base_pr_sets = [
        cross_type_pr_pair_set(x_base_raw[si].numpy(), is_p_np, is_r_np, cutoff=CLOSE_CONTACT_CUTOFF_A)
        for si in range(5)
    ]

    arm_slots: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ALL_EVAL_ARMS}
    for pid in SELECTED_9N9C_OIDS:
        pr = pkt_resolved[pid]
        ev_ca = pr["ca_c1_potential"].evaluate(x_base_raw)
        ev_rep = pr["rep_atom_potential"].evaluate(x_base_raw)
        for si in range(5):
            arm_slots["Base_U_Replay"].append({
                "packet_id": pid,
                "sample_idx": si,
                "is_r2_repeat": False,
                "loss_raw": float(ev_ca["loss_per_sample"][si].item()),
                "sat_count": int(5 - int(ev_ca["n_active"][si].item())),
                "loss_rep_raw": float(ev_rep["loss_per_sample"][si].item()),
                "sat_rep_count": int(5 - int(ev_rep["n_active"][si].item())),
                "base_total_sn": len(base_sn_sets[si]),
                "base_pr_lt15_total": len(base_pr_sets[si]),
            })

    saved_coords: Dict[str, torch.Tensor] = {"Base_U_Replay_raw": x_base_raw}
    packet_logs: Dict[str, Any] = {}
    r2_first_cache: Dict[str, Any] = {}

    def _run_one_steered_arm(
        *,
        pid: str, arm_id: str, site: str, ss_arm: torch.Tensor, zz_arm: torch.Tensor,
        s_cur_opt: Optional[torch.Tensor], z_post_opt: Optional[torch.Tensor],
        opt_meta: Mapping[str, Any], cyc9_wall_s: Optional[float],
    ) -> Dict[str, Any]:
        ev_arm = mint_branch_evidence(
            arm_id=arm_id, intervention_site=site, packet_id=pid,
            s_inputs=s_inputs, s_trunk=ss_arm, zz=zz_arm, s_cur_cyc9=s_cur_opt, z_post_edited=z_post_opt,
        )
        bundle_arm = build_strict_conditioning_bundle_v3(
            distogram_head=dhead, diffusion_module=dmod, feat=f,
            s_inputs=s_inputs, s_trunk=ss_arm, zz=zz_arm, base_s_trunk=ss_base,
            arm_id=arm_id, intervention_site=site, packet_id=pid,
            target_key=target_key, msa_tape_sha=trunk["msa_tape_sha"], model_params_sha=model_params_sha,
            code_version_sha=code_sha, noise_schedule_sha=noise_schedule_sha,
            s_cur_cyc9=s_cur_opt, z_post_edited=z_post_opt,
        )
        l2_diffs = {
            "ss": _tensor_diff_metrics(ss_arm, ss_base),
            "zz": _tensor_diff_metrics(zz_arm, zz_base),
            "logits": _tensor_diff_metrics(bundle_arm["tensors"]["logits"], bundle_base["tensors"]["logits"]),
            "pair_z": _tensor_diff_metrics(bundle_arm["tensors"]["pair_z"], bundle_base["tensors"]["pair_z"]),
            "p_lm": _tensor_diff_metrics(bundle_arm["tensors"]["p_lm"], bundle_base["tensors"]["p_lm"]),
            "c_l": _tensor_diff_metrics(bundle_arm["tensors"]["c_l"], bundle_base["tensors"]["c_l"]),
        }
        _require(l2_diffs["c_l"]["max_abs_diff"] == 0.0, f"{pid} {arm_id}: c_l changed")

        diff_out = run_verified_clean_diffusion(
            bundle=bundle_arm, branch_evidence=ev_arm, distogram_head=dhead, diffusion_module=dmod, feat=f,
            live_s_inputs=s_inputs, live_s_trunk=ss_arm, live_zz=zz_arm, tape=tape5,
            expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha, expected_tape4_sha=tape5_sha,
            tier_a_counter=tier_a_counter, n_steps=200,
        )
        x_arm = diff_out["x_raw"]

        conf_b = run_verified_confidence_scoring(
            bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod,
            confidence_fn=v2.run_confidence_head, configs=host.cfg, feat=f,
            live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=zz_base, x_pred_coords=x_arm,
            expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha,
            tier_a_counter=tier_a_counter, pair_mask=None, chunk_size=chunk_size, triangle_kwargs=tri_kw,
        )
        conf_a = run_verified_confidence_scoring(
            bundle=bundle_arm, branch_evidence=ev_arm, distogram_head=dhead, diffusion_module=dmod,
            confidence_fn=v2.run_confidence_head, configs=host.cfg, feat=f,
            live_s_inputs=s_inputs, live_s_trunk=ss_arm, live_zz=zz_arm, x_pred_coords=x_arm,
            expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
            expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha,
            tier_a_counter=tier_a_counter, pair_mask=None, chunk_size=chunk_size, triangle_kwargs=tri_kw,
        )

        pr = pkt_resolved[pid]
        ev_ca = pr["ca_c1_potential"].evaluate(x_arm)
        ev_rep = pr["rep_atom_potential"].evaluate(x_arm)
        huber_losses = [float(ev_ca["loss_per_sample"][si].item()) for si in range(5)]
        sel_diag = select_primary_and_diagnostic_indices(
            fixed_base_top1_idx=EXPECTED_REAL_ANCHORS["stage1_fixed_top1_idx"],
            primary_source_tag="base_u_fixed_top1",
            base_trunk_scores=conf_b["ranking_scores"], arm_trunk_scores=conf_a["ranking_scores"], huber_losses=huber_losses,
        )

        sample_rows: List[Dict[str, Any]] = []
        for si in range(5):
            x_np = x_arm[si].numpy()
            rmsd_info = compute_per_chain_internal_rmsd(x_np, x_base_raw[si].numpy(), chain_bb_map)
            cc_info = compute_close_contact_diffs(
                x_arm_np=x_np, base_sn_set=base_sn_sets[si], base_pr_set=base_pr_sets[si],
                is_p=is_p_np, is_r=is_r_np, asym_a=asym_a_np, res_a=res_a_np, atom_names=atom_names, cutoff=CLOSE_CONTACT_CUTOFF_A,
            )
            row = {
                "packet_id": pid, "sample_idx": si, "is_r2_repeat": False,
                "loss_raw": huber_losses[si], "sat_count": int(5 - int(ev_ca["n_active"][si].item())),
                "loss_rep_raw": float(ev_rep["loss_per_sample"][si].item()), "sat_rep_count": int(5 - int(ev_rep["n_active"][si].item())),
                "chain_mean_rmsd": rmsd_info["chain_mean_rmsd"], "chain_max_rmsd": rmsd_info["chain_max_rmsd"],
                "per_chain_rmsd": rmsd_info["per_chain_rmsd"], **cc_info,
            }
            sample_rows.append(row)
            arm_slots[arm_id].append(row)

        saved_coords[f"{pid}_{arm_id}_raw"] = x_arm
        out_rec: Dict[str, Any] = {
            "arm_id": arm_id, "intervention_site": site, "packet_id": pid, "is_r2_repeat": False,
            "bundle_provenance": bundle_arm["provenance"],
            "l1_opt_and_injection": opt_meta,
            "l1_post_cycle9_readout": (
                _measure_readout_shift(dhead, zz_base, zz_arm, pr["u_active"], pr["restraint_pair_indices"], proxy64["bin_mask"])
                if site == "M2_pre_cyc9" else None
            ),
            "l2_conditioning_diffs_vs_base": l2_diffs,
            "guard_audit": diff_out["guard_audit"],
            "diffusion_wall_s": diff_out["wall_s"],
            "cyc9_wall_s": cyc9_wall_s,
            "conf_base_trunk": conf_b,
            "conf_arm_trunk": conf_a,
            "selector_isolation": sel_diag,
            "samples": sample_rows,
            "x_raw_sha256": sha256_tensor(x_arm),
        }
        if (pid == R2_REPEAT_OID) and (arm_id == "M1_Row63"):
            r2_first_cache["logits"] = bundle_arm["tensors"]["logits"].detach().cpu().clone()
            r2_first_cache["pair_z"] = bundle_arm["tensors"]["pair_z"].detach().cpu().clone()
            r2_first_cache["p_lm"] = bundle_arm["tensors"]["p_lm"].detach().cpu().clone()
            r2_first_cache["x_raw"] = x_arm.clone()
            r2_first_cache["bundle_provenance"] = bundle_arm["provenance"]
            r2_first_cache["conf_base_trunk"] = conf_b
            r2_first_cache["conf_arm_trunk"] = conf_a
            r2_first_cache["x_raw_sha256"] = out_rec["x_raw_sha256"]
        return out_rec

    # Main 4-packet x 5-arm loop
    for pid in SELECTED_9N9C_OIDS:
        pr = pkt_resolved[pid]
        pkt_entry: Dict[str, Any] = {"opaque_id": pid, "n_u_active_pairs": len(pr["u_active"]), "arms": {}}

        m1_row = optimize_row_space_delta_z(
            distogram_head=dhead, z_src=zz_base, u_active=pr["u_active"], restraint_pair_indices=pr["restraint_pair_indices"],
            denom_k=pr["denom_k"], bin_mask=proxy64["bin_mask"], v_row_f32=bases["v_row_f32"], rms_cross=rms_cross_m1,
            parity_context={"packet_id": pid, "arm_id": "M1_Row63", "site": "M1_post_trunk", "is_r2_repeat": False},
        )
        if pid == R2_REPEAT_OID:
            r2_first_cache["dz"] = m1_row["dz"].detach().cpu().clone()
            r2_first_cache["dz_sha256"] = m1_row["dz_sha256"]
            r2_first_cache["active_vs_full_parity_v2_2"] = m1_row["active_vs_full_parity_v2_2"]
        pkt_entry["arms"]["M1_Row63"] = _run_one_steered_arm(
            pid=pid, arm_id="M1_Row63", site="M1_post_trunk", ss_arm=ss_base, zz_arm=m1_row["z_edit"],
            s_cur_opt=None, z_post_opt=None, opt_meta={k: v for k, v in m1_row.items() if k not in ("dz", "z_edit", "v_pairs")}, cyc9_wall_s=None,
        )

        m1_null = construct_null_delta_z(
            distogram_head=dhead, z_src=zz_base, u_active=pr["u_active"], restraint_pair_indices=pr["restraint_pair_indices"],
            bin_mask=proxy64["bin_mask"], v_row_pairs=m1_row["v_pairs"], v_null_f64=bases["v_null_f64"],
            target_key=target_key, packet_id=pid, site_tag="M1", cap=m1_row["cap_A_units"], cancel_tol=GPU_CANCEL_TOL,
        )
        pkt_entry["arms"]["M1_Null192"] = _run_one_steered_arm(
            pid=pid, arm_id="M1_Null192", site="M1_post_trunk", ss_arm=ss_base, zz_arm=m1_null["z_edit"],
            s_cur_opt=None, z_post_opt=None, opt_meta={k: v for k, v in m1_null.items() if k not in ("dz", "z_edit", "v_pairs")}, cyc9_wall_s=None,
        )

        m1_anti = construct_antisym_delta_z(
            distogram_head=dhead, z_src=zz_base, u_active=pr["u_active"], restraint_pair_indices=pr["restraint_pair_indices"],
            bin_mask=proxy64["bin_mask"], v_row_pairs=m1_row["v_pairs"],
            token_is_protein=tok_info["token_is_protein"], token_is_rna=tok_info["token_is_rna"], cancel_tol=GPU_CANCEL_TOL,
        )
        pkt_entry["arms"]["M1_Antisym"] = _run_one_steered_arm(
            pid=pid, arm_id="M1_Antisym", site="M1_post_trunk", ss_arm=ss_base, zz_arm=m1_anti["z_edit"],
            s_cur_opt=None, z_post_opt=None, opt_meta={k: v for k, v in m1_anti.items() if k not in ("dz", "z_edit")}, cyc9_wall_s=None,
        )
        del m1_row, m1_null, m1_anti
        torch.cuda.empty_cache()

        m2_row = optimize_row_space_delta_z(
            distogram_head=dhead, z_src=z_post_cyc9, u_active=pr["u_active"], restraint_pair_indices=pr["restraint_pair_indices"],
            denom_k=pr["denom_k"], bin_mask=proxy64["bin_mask"], v_row_f32=bases["v_row_f32"], rms_cross=rms_cross_m2,
            parity_context={"packet_id": pid, "arm_id": "M2_PreCyc9_Row63", "site": "M2_pre_cyc9", "is_r2_repeat": False},
        )
        ss_m2r, zz_m2r, w_m2r = _run_cycle9_blocks(v2, s_cur_cyc9, m2_row["z_edit"], chunk_size)
        pkt_entry["arms"]["M2_PreCyc9_Row63"] = _run_one_steered_arm(
            pid=pid, arm_id="M2_PreCyc9_Row63", site="M2_pre_cyc9", ss_arm=ss_m2r, zz_arm=zz_m2r,
            s_cur_opt=s_cur_cyc9, z_post_opt=m2_row["z_edit"],
            opt_meta={k: v for k, v in m2_row.items() if k not in ("dz", "z_edit", "v_pairs")}, cyc9_wall_s=w_m2r,
        )
        del ss_m2r, zz_m2r

        m2_null = construct_null_delta_z(
            distogram_head=dhead, z_src=z_post_cyc9, u_active=pr["u_active"], restraint_pair_indices=pr["restraint_pair_indices"],
            bin_mask=proxy64["bin_mask"], v_row_pairs=m2_row["v_pairs"], v_null_f64=bases["v_null_f64"],
            target_key=target_key, packet_id=pid, site_tag="M2", cap=m2_row["cap_A_units"], cancel_tol=GPU_CANCEL_TOL,
        )
        ss_m2n, zz_m2n, w_m2n = _run_cycle9_blocks(v2, s_cur_cyc9, m2_null["z_edit"], chunk_size)
        pkt_entry["arms"]["M2_PreCyc9_Null192"] = _run_one_steered_arm(
            pid=pid, arm_id="M2_PreCyc9_Null192", site="M2_pre_cyc9", ss_arm=ss_m2n, zz_arm=zz_m2n,
            s_cur_opt=s_cur_cyc9, z_post_opt=m2_null["z_edit"],
            opt_meta={k: v for k, v in m2_null.items() if k not in ("dz", "z_edit", "v_pairs")}, cyc9_wall_s=w_m2n,
        )
        del ss_m2n, zz_m2n, m2_row, m2_null
        gc.collect()
        torch.cuda.empty_cache()
        packet_logs[pid] = pkt_entry

    # --- Gate R2: Independent Repeatability on First Packet `pkt_01` `M1_Row63` (Quarantined, Excluded from 20 Slots!) ---
    pr_r2 = pkt_resolved[R2_REPEAT_OID]
    r2_opt = optimize_row_space_delta_z(
        distogram_head=dhead, z_src=zz_base, u_active=pr_r2["u_active"], restraint_pair_indices=pr_r2["restraint_pair_indices"],
        denom_k=pr_r2["denom_k"], bin_mask=proxy64["bin_mask"], v_row_f32=bases["v_row_f32"], rms_cross=rms_cross_m1,
        parity_context={"packet_id": R2_REPEAT_OID, "arm_id": "M1_Row63", "site": "M1_post_trunk", "is_r2_repeat": True},
    )
    r2_ev = mint_branch_evidence(
        arm_id="M1_Row63", intervention_site="M1_post_trunk", packet_id=R2_REPEAT_OID,
        s_inputs=s_inputs, s_trunk=ss_base, zz=r2_opt["z_edit"],
    )
    r2_bundle = build_strict_conditioning_bundle_v3(
        distogram_head=dhead, diffusion_module=dmod, feat=f,
        s_inputs=s_inputs, s_trunk=ss_base, zz=r2_opt["z_edit"], base_s_trunk=ss_base,
        arm_id="M1_Row63", intervention_site="M1_post_trunk", packet_id=R2_REPEAT_OID,
        target_key=target_key, msa_tape_sha=trunk["msa_tape_sha"], model_params_sha=model_params_sha,
        code_version_sha=code_sha, noise_schedule_sha=noise_schedule_sha,
    )
    r2_diff = run_verified_clean_diffusion(
        bundle=r2_bundle, branch_evidence=r2_ev, distogram_head=dhead, diffusion_module=dmod, feat=f,
        live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=r2_opt["z_edit"], tape=tape5,
        expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha, expected_tape4_sha=tape5_sha,
        tier_a_counter=tier_a_counter, n_steps=200,
    )
    r2_conf_b = run_verified_confidence_scoring(
        bundle=bundle_base, branch_evidence=ev_base, distogram_head=dhead, diffusion_module=dmod,
        confidence_fn=v2.run_confidence_head, configs=host.cfg, feat=f,
        live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=zz_base, x_pred_coords=r2_diff["x_raw"],
        expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha,
        tier_a_counter=tier_a_counter, pair_mask=None, chunk_size=chunk_size, triangle_kwargs=tri_kw,
    )
    r2_conf_a = run_verified_confidence_scoring(
        bundle=r2_bundle, branch_evidence=r2_ev, distogram_head=dhead, diffusion_module=dmod,
        confidence_fn=v2.run_confidence_head, configs=host.cfg, feat=f,
        live_s_inputs=s_inputs, live_s_trunk=ss_base, live_zz=r2_opt["z_edit"], x_pred_coords=r2_diff["x_raw"],
        expected_target_key=target_key, expected_msa_tape_sha=trunk["msa_tape_sha"], expected_model_params_sha=model_params_sha,
        expected_code_version_sha=code_sha, expected_noise_schedule_sha=noise_schedule_sha,
        tier_a_counter=tier_a_counter, pair_mask=None, chunk_size=chunk_size, triangle_kwargs=tri_kw,
    )
    r2_diffs = {
        "dz_max_abs_diff": float((r2_opt["dz"].detach().cpu() - r2_first_cache["dz"]).abs().max().item()),
        "logits_max_abs_diff": float((r2_bundle["tensors"]["logits"].detach().cpu() - r2_first_cache["logits"]).abs().max().item()),
        "pair_z_max_abs_diff": float((r2_bundle["tensors"]["pair_z"].detach().cpu() - r2_first_cache["pair_z"]).abs().max().item()),
        "p_lm_max_abs_diff": float((r2_bundle["tensors"]["p_lm"].detach().cpu() - r2_first_cache["p_lm"]).abs().max().item()),
        "x_raw_max_abs_diff": float((r2_diff["x_raw"] - r2_first_cache["x_raw"]).abs().max().item()),
    }
    r2_conf_b_diff = compare_full_confidence_tuples(r2_first_cache["conf_base_trunk"], r2_conf_b, tol=1e-5, raise_on_fail=False)
    r2_conf_a_diff = compare_full_confidence_tuples(r2_first_cache["conf_arm_trunk"], r2_conf_a, tol=1e-5, raise_on_fail=False)
    r2_pass = all(v <= 1e-5 for v in r2_diffs.values()) and r2_conf_b_diff["passed"] and r2_conf_a_diff["passed"]

    # Check VRAM guard & ALL dynamic R3 + gate evaluations BEFORE publishing ANY file!
    vram_end = check_vram_guard()
    r3_audit = compute_r3_audit(
        expected_n_steps=200,
        expected_n_packets=len(SELECTED_9N9C_OIDS),
        tier_a_counter_dict=tier_a_counter.to_dict(),
        base_guard_audit=res_base["guard_audit"],
        base_dual_conf_audit=base_dual_conf_audit,
        base_conf1=conf_base_1,
        base_conf2=conf_base_2,
        r2_guard_audit=r2_diff["guard_audit"],
        r2_conf_base=r2_conf_b,
        r2_conf_arm=r2_conf_a,
        r2_parity_v2_2=r2_opt["active_vs_full_parity_v2_2"],
        r2_first_parity_v2_2=r2_first_cache["active_vs_full_parity_v2_2"],
        packet_logs=packet_logs,
    )
    tech_gates = {
        "R1_zero_edit_replay": bool(r1_ss_diff == 0.0 and r1_zz_diff == 0.0 and r1_base_max_diff <= 1e-5),
        "R2_pkt01_repeatability": bool(r2_pass),
        "R3_finite_bundles_and_entry_cancel": bool(r3_audit["passed"]),
    }
    gate_eval = evaluate_stage1b_gates(
        arm_slots=arm_slots,
        tech_gates=tech_gates,
        packet_ids=SELECTED_9N9C_OIDS,
        n_samples=5,
        fixed_top1_idx=EXPECTED_REAL_ANCHORS["stage1_fixed_top1_idx"],
    )
    total_wall_s = time.perf_counter() - t_total_0

    r2_coords_payload = {"R2_REPEAT_EXCLUDED_pkt_01_M1_Row63_raw": r2_diff["x_raw"]}
    lock_obj: Dict[str, Any] = {
        "schema": "phase5_card2c_stage1b_9N9C_u_blind_lock_v5",
        "evidentiary_label": (
            "Exploratory Blind Functional-Coupling Pilot on ONE Exposed Dev Target (9N9C, set u, S=5, 4 packets "
            "pkt_01/03/04/06 from prior Stage-1b/1c selection; 0 unexposed targets). Zero Diffusion VJP, Zero Reference Eval."
        ),
        "runner_sha256": code_sha,
        "uid": int(os.getuid()),
        "runtime_versions": collect_runtime_versions(),
        "verified_anchors": EXPECTED_REAL_ANCHORS,
        "noise_schedule_sha256": noise_schedule_sha,
        "token_polymer_counts": {k: tok_info[k] for k in ("n_tokens", "n_atoms", "n_prot_tokens", "n_rna_tokens", "n_other_tokens", "n_cross_directed_pairs")},
        "distogram_proxy": {k: v for k, v in proxy64.items() if k != "bin_mask"},
        "subspace_bases": {
            "rank_raw_fp32_eps": bases["rank_raw_fp32_eps"],
            "rank_centered_fp32_eps": bases["rank_centered_fp32_eps"],
            "null_raw_dim": bases["null_raw_dim"],
            "v_row_f64_sha256": bases["v_row_f64_sha256"],
            "v_row_f32_sha256": bases["v_row_f32_sha256"],
            "v_null_f64_sha256": bases["v_null_f64_sha256"],
            "v_null_f32_sha256": bases["v_null_f32_sha256"],
            "fp64_checks": bases["fp64_checks"],
        },
        "rms_cross_f64": {"M1_zz_cyc9": rms_cross_m1, "M2_z_post_cyc9": rms_cross_m2},
        "tier_a_counter": tier_a_counter.to_dict(),
        "gate_r1_replay": {
            "cyc9_zero_edit_ss_max_abs_diff": r1_ss_diff,
            "cyc9_zero_edit_zz_max_abs_diff": r1_zz_diff,
            "cyc9_zero_edit_wall_s": cyc9_zero_s,
            "base_u_raw_repro_max_abs_diff": r1_base_max_diff,
            "base_u_raw_repro_exact_equal": r1_base_exact_eq,
        },
        "base_u_replay": {
            "bundle_provenance": bundle_base["provenance"],
            "x_raw_sha256": sha256_tensor(x_base_raw),
            "diffusion_wall_s": res_base["wall_s"],
            "guard_audit": res_base["guard_audit"],
            "dual_conf_6field_audit": base_dual_conf_audit,
            "conf_base_call1": conf_base_1,
            "conf_base_call2": conf_base_2,
            "samples_20_slots": arm_slots["Base_U_Replay"],
        },
        "gate_r2_repeatability": {
            "packet_id": R2_REPEAT_OID,
            "arm_id": "M1_Row63",
            "excluded_from_summary_slots": True,
            "passed": r2_pass,
            "diffs": r2_diffs,
            "conf_base_6field_diff": r2_conf_b_diff,
            "conf_arm_6field_diff": r2_conf_a_diff,
            "guard_audit": r2_diff["guard_audit"],
            "diffusion_wall_s": r2_diff["wall_s"],
            "first_run": {
                "dz_sha256": r2_first_cache["dz_sha256"],
                "x_raw_sha256": r2_first_cache["x_raw_sha256"],
                "active_vs_full_parity_v2_2": r2_first_cache["active_vs_full_parity_v2_2"],
                "bundle_provenance": r2_first_cache["bundle_provenance"],
                "conf_base_trunk": r2_first_cache["conf_base_trunk"],
                "conf_arm_trunk": r2_first_cache["conf_arm_trunk"],
            },
            "repeat_run": {
                "dz_sha256": r2_opt["dz_sha256"],
                "x_raw_sha256": sha256_tensor(r2_diff["x_raw"]),
                "active_vs_full_parity_v2_2": r2_opt["active_vs_full_parity_v2_2"],
                "bundle_provenance": r2_bundle["provenance"],
                "conf_base_trunk": r2_conf_b,
                "conf_arm_trunk": r2_conf_a,
            },
            "repeat_coords_filename": "r2_repeat_excluded_coords.pt",
        },
        "gate_r3_audit": r3_audit,
        "trunk_s": trunk["trunk_s"],
        "vram_trunk": vram_trunk,
        "vram_end": vram_end,
        "total_wall_s": round(total_wall_s, 3),
        "coords_filename": "stage1b_9N9C_u_raw_coords.pt",
        "packets": packet_logs,
        "gate_evaluation": gate_eval,
    }

    # Stage binary coords FIRST inside private _staging/, embed their exact SHAs into lock_obj,
    # verify strict-finite JSON + round-trip re-aggregation, then atomically publish & freeze 0444!
    coords_sha = publisher.stage_file("stage1b_9N9C_u_raw_coords.pt", lambda p: torch.save(saved_coords, p))
    r2_coords_sha = publisher.stage_file("r2_repeat_excluded_coords.pt", lambda p: torch.save(r2_coords_payload, p))
    lock_obj["coords_pt_sha256"] = coords_sha
    lock_obj["gate_r2_repeatability"]["repeat_coords_pt_sha256"] = r2_coords_sha

    lock_json_str = strict_json_dumps(lock_obj)
    reagg_check = reaggregate_gates_from_lock_dict(json.loads(lock_json_str), expected_n_steps=200)
    _require(reagg_check["r3_audit"] == r3_audit, "Lock JSON R3 round-trip mismatch")
    _require(reagg_check["gate_evaluation"] == gate_eval, "Lock JSON gate_evaluation round-trip mismatch")

    publisher.stage_file("stage1b_9N9C_u_blind_lock.json", lambda p: p.write_text(lock_json_str))
    pub_info = publisher.commit_0444()
    return {"lock": lock_obj, "publish_manifest": pub_info}


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #2C Stage-1b Trunk-Steering Pilot Runner v5")
    ap.add_argument("--smoke_test", action="store_true", help="Run pure CPU synthetic smoke test as nobody (zero real data/ckpt/GPU)")
    ap.add_argument("--smoke_out", type=str, default=None, help="Output JSON path for CPU smoke test (exclusive creation)")
    ap.add_argument("--run_9n9c_gpu", action="store_true", help="Run real 9N9C set u blind GPU pilot (requires explicit sign-off)")
    ap.add_argument("--out_dir", type=str, default=None, help="New exclusive output directory for real 9N9C GPU pilot")
    args = ap.parse_args()

    _require(bool(args.smoke_test) ^ bool(args.run_9n9c_gpu), "Specify exactly one of --smoke_test or --run_9n9c_gpu")
    if args.smoke_test:
        res = run_cpu_smoke_test(args.smoke_out)
        print(strict_json_dumps({"ALL_SMOKE_TESTS_PASSED": res["ALL_SMOKE_TESTS_PASSED"], "runner_sha256": res["runner_sha256"]}), end="")
    else:
        _require(args.out_dir is not None, "--out_dir is required with --run_9n9c_gpu")
        res = run_real_9n9c_gpu_pilot(args.out_dir)
        print(strict_json_dumps({"status": res["lock"]["gate_evaluation"]["status"], "publish": res["publish_manifest"]["status"]}), end="")


if __name__ == "__main__":
    main()
