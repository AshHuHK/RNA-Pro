#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 Zero-Data CPU Pre-Audit v2: Protenix-v2 C1' Adapter & Direct-x0 Wrapper.

Supersedes v1 (df061d5f -> aac1586f, preserved untouched as permanent discrepancy record per §208.2)
by closing ALL Codex #1 §208.2-4 findings:

1. Exact Frozen Pre-Lock Logarithmic Flat-Bottom Cauchy Formula & Cross-Parity Against d7b1ea5b (§208.2):
   - Restores exact frozen formula (06b6712a L95-98 & d7b1ea5b L493-499):
     r_raw = ||x_i - x_j|| (< 1e-6 -> ERR_COINCIDENT_PAIR_ATOMS),
     d = sqrt(||x_i - x_j||^2 + eps^2) with eps = 1e-8 A,
     v = max(0, d - d_high) + max(0, d_low - d),
     E = 0.5 * w * k * delta^2 * log1p((v / delta)^2),
     |dE/dd| = w * k * v / (1 + (v / delta)^2),
     grad_xi = (dE/dd / d) * (x_i - x_j)  (fixes v1's missing factor of delta=4!).
   - Directly cross-verifies energy, gradient, uncapped/capped displacements against frozen d7b1ea5b
     (SHA-verified before import) across lower/upper/boundary/interior/coincident/batched cases +
     central finite differences (d=12, w=1 -> E=0.356009743, mu=0.1 -> 0.117359413, mu=1.5 -> 0.5 cap).
   - Validates ALL optional parameters (d_low, d_high, k, delta, eps, t_stop, t_max, atom_cap, mu,
     t_hat_scalar) AND typed tensor triplet (pair_i, pair_j, weights) strictly BEFORE any early return
     (catching k=0, delta=0, d_low=99, t_stop=NaN, bools, device/dtype mismatch even at mu=0, t=1!).
   - Separates Python-list plan representation from validated torch.Tensor conversion helper.

2. Complete Bidirectional Keyset Equality, Independent Reverse-Table Derivation, Separate `ref_mask` vs
   Synthetic Atom-Slot Role, and True Non-Crossing / Unknown-Entity / Copy-Count Enforcement (§208.3):
   - Enforces exact 3-way equality of (entity_id, asym_id, sym_id, residue_index) keysets across
     expected_rna_instances, actual valid RNA tokens, and resolved C1' atoms (catching Codex #1's
     6+6 vs 5+5 extra-residue counterexample, orphan tokens, and same-entity copy sequence mismatch!).
   - Derives forward input_feature_dict and independent_atom_reverse_table via two separate functions
     from high-level declarative chain specs (NO shared `atom_records` list!).
   - Strictly separates Protenix `ref_mask` (reference conformer mask, featurizer.py L194/414) from
     explicit synthetic `atom_slot_role` (VALID_POLYMER vs PADDING_SLOT vs PSEUDO_ATOM vs UNKNOWN_SLOT).
   - Enforces true non-crossing check (`i1 < i2 < j1 < j2` catches Codex #1's (0,3)+(1,4)), unknown
     entity rejection, and exact expected_entity_copy_counts check.

3. Pre-Writeback FP64 Proposed vs Post-Writeback FP32 Realized Metrics & Honest Reporting (§208.4):
   - Reports BOTH pre-writeback FP64 proposed updates (theoretical conservation: max disp <= 0.5,
     net force ~0, centered/origin torque ~0) AND post-writeback FP32 realized updates
     (x0_guided_fp32.double() - x0_raw_fp32.double(): realized max disp, count strictly > 0.5,
     realized net displacement, origin & centered torque, coordinate scale, cumulative displacements).
   - Reports per-sample energy breakdowns across all 5 samples (never extrapolating aggregate mean).
   - Labels `post_import_sys_modules_snapshot` honestly as a post-import module snapshot (NOT a kernel
     I/O trace) and includes explicit runtime stepwise assertions.

Strictly offline, zero-GPU, zero-network, zero-weights, zero-real-targets, nobody (65534:65534).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import socket
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# =============================================================================
# PRE-IMPORT HARD GUARDS (Codex #1 §206.3(a))
# =============================================================================
if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_ADAPTER_PREAUDIT_V2")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_ADAPTER_PREAUDIT_V2")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import scipy
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

from protenix import version as ptx_version
from protenix.data import constants as ptx_const
from protenix.model import generator as ptx_gen
from protenix.model import utils as ptx_utils

# =============================================================================
# PINNED PROVENANCE & FROZEN CARD #5 C5-1 GUIDANCE CONSTANTS (06b6712a L95-98)
# =============================================================================
PINNED_GENERATOR_SHA256 = "822be0a1a872f7f725a2690258c676d9e5fb5510f7a92f72ef0d8c4f04db164a"
PINNED_UTILS_SHA256 = "81784461673c929002f59a43c4a8980e7c638a01e0d0a7d8ec14263b0c76f5ef"
PINNED_CONSTANTS_SHA256 = "10a526bd64e1206052c307239ff92109c245aec3d2c10e6ef0d4deae295092a4"
PINNED_FEATURIZER_SHA256 = "21b8829aa46d66dd09ebdf1cecff90b91cb938aa49c39df8ed36c50ca4e5a14b"
PINNED_PROTENIX_MODEL_SHA256 = "2ab922aae47e9344d92f515c450c2bd8182aa5c63e60329b5fbd9ed9f8eac163"
PINNED_NATIVE_201_FP32_SCHED_SHA256 = "05f6e75ab26b1b9e4803f8575666304bd1435dbb94a932a410059164b487c2d3"
PINNED_GATE0_SYNTH_V3_SHA256 = "d7b1ea5b2b7b1f2b2bd17caa4ea729f47d06aeb491dfce631b58c5ef6a735dae"

LOCKED_D_LOW_A = 9.8
LOCKED_D_HIGH_A = 11.4
LOCKED_CAUCHY_K = 2.0
LOCKED_CAUCHY_DELTA_A = 4.0
LOCKED_DIST_EPS_A = 1e-8
LOCKED_T_STOP_A = 2.0
LOCKED_T_MAX_A = 165.0
LOCKED_ATOM_CAP_A = 0.5
LOCKED_MIN_PAIR_DIST_A = 1e-6

C1PRIME_PADDED_4 = "C1' "
CANONICAL_RNA_BASE_TO_RESTYPE: Dict[str, int] = {
    b: int(ptx_const.RNA_STD_RESIDUES[b]) for b in ("A", "G", "C", "U")
}
RNA_RESTYPE_ID_SET: Set[int] = set(int(v) for v in ptx_const.RNA_STD_RESIDUES.values())
ALLOWED_ATOM_SLOT_ROLES: Set[str] = {"VALID_POLYMER", "PADDING_SLOT", "PSEUDO_ATOM", "UNKNOWN_SLOT"}


class AdapterSafeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _is_real_number(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


def _tensor_fingerprint(t: Optional[torch.Tensor]) -> Dict[str, Any]:
    if t is None:
        return {"is_none": True}
    cpu_contig = t.detach().cpu().contiguous()
    raw = cpu_contig.numpy().tobytes()
    return {
        "is_none": False,
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "device": str(t.device),
        "numel": int(t.numel()),
        "data_ptr": int(t.data_ptr()),
        "bytes_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _snapshot_feature_dict(feat: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {k: _tensor_fingerprint(v) for k, v in sorted(feat.items())}


def _rng_state_digest() -> Dict[str, str]:
    t_state = torch.get_rng_state().numpy().tobytes()
    np_st = np.random.get_state()
    np_payload = (
        np_st[0].encode("utf-8")
        + np_st[1].tobytes()
        + f"|{np_st[2]}|{np_st[3]}|{np_st[4]:.17g}".encode("utf-8")
    )
    return {
        "torch_rng_sha256": hashlib.sha256(t_state).hexdigest(),
        "numpy_rng_sha256": hashlib.sha256(np_payload).hexdigest(),
    }


def encode_ref_atom_name_chars_static(atom_names: Sequence[str]) -> torch.Tensor:
    """Exact static formula from Protenix Featurizer.ref_atom_name_chars_encoded (21b8829a L122-144)."""
    n = len(atom_names)
    padded = "".join(name.ljust(4)[:4] for name in atom_names)
    char_codes = np.frombuffer(padded.encode("ascii"), dtype=np.uint8)
    indices = (char_codes.astype(np.int64) - 32).clip(0, 63)
    indices_tensor = torch.from_numpy(indices).reshape(n, 4)
    return torch.nn.functional.one_hot(indices_tensor, num_classes=64).long()


def decode_single_atom_name_chars_strict(one_hot_4x64: torch.Tensor) -> str:
    if one_hot_4x64.ndim != 2 or tuple(one_hot_4x64.shape) != (4, 64):
        raise AdapterSafeError("ERR_INVALID_ATOM_NAME_CHARS_SHAPE")
    vals = one_hot_4x64.detach().cpu()
    if vals.dtype == torch.bool:
        raise AdapterSafeError("ERR_INVALID_ATOM_NAME_ONEHOT")
    if vals.dtype.is_floating_point and not torch.isfinite(vals).all().item():
        raise AdapterSafeError("ERR_INVALID_ATOM_NAME_ONEHOT")
    if not ((vals == 0) | (vals == 1)).all().item():
        raise AdapterSafeError("ERR_INVALID_ATOM_NAME_ONEHOT")
    if not (vals.sum(dim=-1) == 1).all().item():
        raise AdapterSafeError("ERR_INVALID_ATOM_NAME_ONEHOT")
    idxs = vals.argmax(dim=-1).tolist()
    return "".join(chr(int(i) + 32) for i in idxs)


# =============================================================================
# PROVENANCE & POST-IMPORT SYS.MODULES SNAPSHOT
# =============================================================================
def audit_protenix_source_provenance() -> Dict[str, Any]:
    gen_path = Path(ptx_gen.__file__).resolve()
    utils_path = Path(ptx_utils.__file__).resolve()
    const_path = Path(ptx_const.__file__).resolve()
    feat_path = (PROTENIX_ROOT / "protenix/data/core/featurizer.py").resolve()
    model_path = (PROTENIX_ROOT / "protenix/model/protenix.py").resolve()

    if _sha256_file(gen_path) != PINNED_GENERATOR_SHA256:
        raise AdapterSafeError("ERR_GENERATOR_SHA_MISMATCH")
    if _sha256_file(utils_path) != PINNED_UTILS_SHA256:
        raise AdapterSafeError("ERR_UTILS_SHA_MISMATCH")
    if _sha256_file(const_path) != PINNED_CONSTANTS_SHA256:
        raise AdapterSafeError("ERR_CONSTANTS_SHA_MISMATCH")
    if _sha256_file(feat_path) != PINNED_FEATURIZER_SHA256:
        raise AdapterSafeError("ERR_FEATURIZER_SHA_MISMATCH")
    if _sha256_file(model_path) != PINNED_PROTENIX_MODEL_SHA256:
        raise AdapterSafeError("ERR_PROTENIX_MODEL_SHA_MISMATCH")

    forbidden_mods = ["protenix.data.core.ccd", "protenix.data.core.featurizer", "configs.configs_data", "biotite"]
    if any(m in sys.modules for m in forbidden_mods):
        raise AdapterSafeError("ERR_UNEXPECTED_DB_MODULE_IMPORTED")

    ptx_dir = PROTENIX_ROOT.resolve()
    imported_protenix: Dict[str, Dict[str, Any]] = {}
    for mname in sorted(sys.modules.keys()):
        mod = sys.modules.get(mname)
        mfile = getattr(mod, "__file__", None)
        if not mfile:
            continue
        p = Path(mfile).resolve()
        if (p == ptx_dir or ptx_dir in p.parents) and p.is_file():
            imported_protenix[mname] = {
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
                "sha256": _sha256_file(p),
            }

    return {
        "protenix_version": str(getattr(ptx_version, "__version__", "UNKNOWN")),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "scipy_version": str(scipy.__version__),
        "n_imported_local_protenix_modules": len(imported_protenix),
        "imported_local_protenix_modules": imported_protenix,
        "statically_hash_verified_not_imported": {
            "featurizer.py": {"path": str(feat_path), "size_bytes": int(feat_path.stat().st_size), "sha256": _sha256_file(feat_path)},
            "protenix.py": {"path": str(model_path), "size_bytes": int(model_path.stat().st_size), "sha256": _sha256_file(model_path)},
        },
        "post_import_sys_modules_snapshot": {
            "snapshot_scope": "POST_IMPORT_SYS_MODULES_SNAPSHOT_NOT_KERNEL_IO_TRACE",
            "ccd_in_sys_modules": False,
            "featurizer_in_sys_modules": False,
            "configs_data_in_sys_modules": False,
            "biotite_in_sys_modules": False,
        },
    }


def _load_frozen_gate0_synth_v3_module() -> Any:
    p = (CARD5_DIR / "test_phase5_card5_rna2d_directx0_synth_v3.py").resolve()
    if _sha256_file(p) != PINNED_GATE0_SYNTH_V3_SHA256:
        raise AdapterSafeError("ERR_GATE0_SYNTH_V3_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("frozen_gate0_synth_v3", str(p))
    if spec is None or spec.loader is None:
        raise AdapterSafeError("ERR_GATE0_SYNTH_V3_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# PART 1: NATIVE 201-PT FP32 SCHEDULE AUDIT (822be0a1 & 05f6e75a)
# =============================================================================
def audit_native_201_fp32_schedule() -> Dict[str, Any]:
    sched = ptx_gen.InferenceNoiseScheduler(
        s_max=160.0, s_min=4e-4, rho=7, sigma_data=16.0
    )(N_step=200, device=torch.device("cpu"), dtype=torch.float32)

    if tuple(sched.shape) != (201,) or sched.dtype != torch.float32:
        raise AdapterSafeError("ERR_NATIVE_SCHED_SHAPE_OR_DTYPE")
    if float(sched[-1].item()) != 0.0:
        raise AdapterSafeError("ERR_NATIVE_SCHED_LAST_NOT_ZERO")

    sched_sha = hashlib.sha256(sched.numpy().tobytes()).hexdigest()
    if sched_sha != PINNED_NATIVE_201_FP32_SCHED_SHA256:
        raise AdapterSafeError("ERR_NATIVE_SCHED_SHA_MISMATCH")

    active_steps: List[int] = []
    pre_steps: List[int] = []
    tail_steps: List[int] = []
    t_hat_by_step: List[float] = []
    for step_i in range(200):
        c_last = sched[step_i]
        c_next = sched[step_i + 1]
        gamma = 0.8 if float(c_next.item()) > 1.0 else 0.0
        t_hat_val = float((c_last * (gamma + 1.0)).item())
        t_hat_by_step.append(t_hat_val)
        if LOCKED_T_STOP_A < t_hat_val <= LOCKED_T_MAX_A:
            active_steps.append(step_i)
        elif t_hat_val > LOCKED_T_MAX_A:
            pre_steps.append(step_i)
        else:
            tail_steps.append(step_i)

    assert pre_steps == list(range(0, 90))
    assert active_steps == list(range(90, 160))
    assert tail_steps == list(range(160, 200))

    return {
        "shape": list(sched.shape),
        "dtype": str(sched.dtype),
        "bytes_sha256": sched_sha,
        "matches_pinned_05f6e75a": True,
        "last_entry_exact_zero": True,
        "gamma_rule": "c[i+1] > 1.0 (generator.py L207)",
        "n_pre_inactive_steps": 90,
        "active_step_range": [90, 159],
        "n_active_steps": 70,
        "tail_inactive_range": [160, 199],
        "n_tail_inactive_steps": 40,
        "boundary_t_hat_fp32": {
            "step_89": round(t_hat_by_step[89], 7),
            "step_90": round(t_hat_by_step[90], 7),
            "step_159": round(t_hat_by_step[159], 7),
            "step_160": round(t_hat_by_step[160], 7),
            "step_199": round(t_hat_by_step[199], 7),
        },
    }


# =============================================================================
# PART 2: BIDIRECTIONAL PROTENIX C1' ADAPTER (§208.3 FULL KEYSET + ROLE SPLIT!)
# =============================================================================
def extract_and_validate_protenix_rna_c1prime_map(
    input_feature_dict: Dict[str, torch.Tensor],
    expected_rna_instances: Sequence[Dict[str, Any]],
    independent_atom_reverse_table: Dict[int, Dict[str, Any]],
) -> Dict[Tuple[int, int, int], List[int]]:
    """Bidirectional cross-validation enforcing:
    - strict type(k) is int and contiguous 0..N_atom-1 keys on independent_atom_reverse_table;
    - strict separation between Protenix `ref_mask` (reference conformer mask, featurizer.py L194/414)
      and explicit synthetic `atom_slot_role` (VALID_POLYMER vs PADDING_SLOT vs PSEUDO_ATOM vs UNKNOWN_SLOT);
    - exact 3-way equality of (entity_id, asym_id, sym_id, residue_index) keysets across
      expected_rna_instances, actual valid RNA tokens, and resolved unique C1' atoms;
    - zero orphan tokens, zero extra RNA residues, and identical sequence/residue layout across copies
      of the same RNA entity!
    """
    req_keys = (
        "atom_to_token_idx",
        "ref_mask",
        "is_rna",
        "ref_atom_name_chars",
        "token_index",
        "entity_id",
        "asym_id",
        "sym_id",
        "residue_index",
        "restype",
    )
    for rk in req_keys:
        if rk not in input_feature_dict or not isinstance(input_feature_dict[rk], torch.Tensor):
            raise AdapterSafeError("ERR_MISSING_REQUIRED_FEATURE_TENSOR")

    atom_to_token = input_feature_dict["atom_to_token_idx"].detach().cpu()
    ref_mask = input_feature_dict["ref_mask"].detach().cpu()
    is_rna = input_feature_dict["is_rna"].detach().cpu()
    atom_name_chars = input_feature_dict["ref_atom_name_chars"].detach().cpu()
    token_index = input_feature_dict["token_index"].detach().cpu()
    entity_id = input_feature_dict["entity_id"].detach().cpu()
    asym_id = input_feature_dict["asym_id"].detach().cpu()
    sym_id = input_feature_dict["sym_id"].detach().cpu()
    residue_index = input_feature_dict["residue_index"].detach().cpu()
    restype = input_feature_dict["restype"].detach().cpu()

    for int_t in (atom_to_token, ref_mask, is_rna, token_index, entity_id, asym_id, sym_id, residue_index):
        if int_t.dtype == torch.bool or int_t.dtype.is_floating_point:
            raise AdapterSafeError("ERR_NON_INT_FEATURE_TENSOR_DTYPE")
    if atom_name_chars.dtype == torch.bool or restype.dtype == torch.bool:
        raise AdapterSafeError("ERR_BOOL_ONEHOT_TENSOR_DTYPE")

    if atom_to_token.ndim != 1 or ref_mask.ndim != 1 or is_rna.ndim != 1 or atom_name_chars.ndim != 3:
        raise AdapterSafeError("ERR_INVALID_ATOM_TENSOR_NDIM")
    n_atoms = int(atom_to_token.shape[0])
    if (
        int(ref_mask.shape[0]) != n_atoms
        or int(is_rna.shape[0]) != n_atoms
        or tuple(atom_name_chars.shape) != (n_atoms, 4, 64)
    ):
        raise AdapterSafeError("ERR_ATOM_TENSOR_LENGTH_MISMATCH")

    if (
        token_index.ndim != 1
        or entity_id.ndim != 1
        or asym_id.ndim != 1
        or sym_id.ndim != 1
        or residue_index.ndim != 1
        or restype.ndim != 2
    ):
        raise AdapterSafeError("ERR_INVALID_TOKEN_TENSOR_NDIM")
    n_tokens = int(token_index.shape[0])
    if (
        int(entity_id.shape[0]) != n_tokens
        or int(asym_id.shape[0]) != n_tokens
        or int(sym_id.shape[0]) != n_tokens
        or int(residue_index.shape[0]) != n_tokens
        or int(restype.shape[0]) != n_tokens
        or int(restype.shape[1]) < 32
    ):
        raise AdapterSafeError("ERR_TOKEN_TENSOR_LENGTH_MISMATCH")
    if not torch.equal(token_index, torch.arange(n_tokens, dtype=token_index.dtype)):
        raise AdapterSafeError("ERR_INVALID_TOKEN_INDEX_SEQUENCE")

    # 1. Strict type(k) is int validation on independent_atom_reverse_table BEFORE ANY lookup
    if type(independent_atom_reverse_table) is not dict:
        raise AdapterSafeError("ERR_REV_TABLE_NOT_DICT")
    rev_int_keys: Set[int] = set()
    for k in independent_atom_reverse_table.keys():
        if type(k) is not int:
            raise AdapterSafeError("ERR_REV_TABLE_NON_INT_KEY")
        rev_int_keys.add(k)
    if len(rev_int_keys) != n_atoms or rev_int_keys != set(range(n_atoms)):
        raise AdapterSafeError("ERR_REV_TABLE_INCOMPLETE_KEYS")

    # 2. Validate expected_rna_instances + same-entity copy sequence/residue consistency!
    if len(expected_rna_instances) == 0:
        raise AdapterSafeError("ERR_EMPTY_EXPECTED_RNA_INSTANCES")
    expected_by_asym: Dict[int, Dict[str, Any]] = {}
    seen_ent_sym: Set[Tuple[int, int]] = set()
    entity_canonical_layout: Dict[int, Tuple[str, Tuple[int, ...]]] = {}
    expected_rna_res_keys: Set[Tuple[int, int, int, int]] = set()

    for inst in expected_rna_instances:
        for fk in ("entity_id", "asym_id", "sym_id"):
            if type(inst.get(fk)) is not int:
                raise AdapterSafeError("ERR_EXPECTED_INSTANCE_NON_INT_ID")
        seq = inst.get("sequence")
        res_idxs = inst.get("expected_residue_indices")
        if type(seq) is not str or len(seq) == 0 or not set(seq).issubset({"A", "C", "G", "U"}):
            raise AdapterSafeError("ERR_EXPECTED_INSTANCE_INVALID_SEQ")
        if type(res_idxs) is not list or len(res_idxs) != len(seq):
            raise AdapterSafeError("ERR_EXPECTED_INSTANCE_RES_LEN_MISMATCH")
        if any(type(r) is not int for r in res_idxs) or len(set(res_idxs)) != len(res_idxs):
            raise AdapterSafeError("ERR_EXPECTED_INSTANCE_INVALID_RES_INDICES")
        eid, aid, sid = inst["entity_id"], inst["asym_id"], inst["sym_id"]
        if aid in expected_by_asym or (eid, sid) in seen_ent_sym:
            raise AdapterSafeError("ERR_DUPLICATE_EXPECTED_RNA_INSTANCE")
        layout = (seq, tuple(res_idxs))
        if eid in entity_canonical_layout and entity_canonical_layout[eid] != layout:
            raise AdapterSafeError("ERR_SAME_ENTITY_COPY_SEQUENCE_MISMATCH")
        entity_canonical_layout[eid] = layout
        seen_ent_sym.add((eid, sid))
        expected_by_asym[aid] = inst
        for rid in res_idxs:
            expected_rna_res_keys.add((eid, aid, sid, rid))

    # 3. Validate ALL token restype one-hots and uniqueness of token (entity, asym, sym, residue) keys!
    token_restype_id: List[int] = []
    token_key4_by_idx: List[Tuple[int, int, int, int]] = []
    seen_token_key4: Set[Tuple[int, int, int, int]] = set()
    all_rna_token_keys: Set[Tuple[int, int, int, int]] = set()
    for t in range(n_tokens):
        row = restype[t]
        if not (((row == 0) | (row == 1)).all().item() and int(row.sum().item()) == 1):
            raise AdapterSafeError("ERR_INVALID_RESTYPE_ONEHOT")
        rtype = int(row.argmax().item())
        token_restype_id.append(rtype)
        tk4 = (
            int(entity_id[t].item()),
            int(asym_id[t].item()),
            int(sym_id[t].item()),
            int(residue_index[t].item()),
        )
        if tk4 in seen_token_key4:
            raise AdapterSafeError("ERR_DUPLICATE_TOKEN_RESIDUE_KEY")
        seen_token_key4.add(tk4)
        token_key4_by_idx.append(tk4)
        if rtype in RNA_RESTYPE_ID_SET:
            all_rna_token_keys.add(tk4)

    # 4. Bidirectional atom-by-atom cross-check separating ref_mask from atom_slot_role (§208.3!)
    tokens_with_valid_atoms: Set[int] = set()
    observed_valid_rna_res_keys: Set[Tuple[int, int, int, int]] = set()
    c1prime_candidates: Dict[Tuple[int, int, int, int], List[int]] = {}
    token_seen_restype_for_key: Dict[Tuple[int, int, int, int], Set[int]] = {}

    for a in range(n_atoms):
        rev = independent_atom_reverse_table[a]
        if type(rev) is not dict:
            raise AdapterSafeError("ERR_REV_TABLE_ROW_NOT_DICT")
        role = rev.get("atom_slot_role")
        if type(role) is not str or role not in ALLOWED_ATOM_SLOT_ROLES:
            raise AdapterSafeError("ERR_REV_TABLE_INVALID_ATOM_SLOT_ROLE")
        if type(rev.get("is_rna")) is not bool:
            raise AdapterSafeError("ERR_REV_TABLE_NON_BOOL_FLAG")
        if type(rev.get("atom_name")) is not str:
            raise AdapterSafeError("ERR_REV_TABLE_INVALID_ATOM_NAME")

        rm_val = int(ref_mask[a].item())
        if rm_val not in (0, 1):
            raise AdapterSafeError("ERR_INVALID_REF_MASK_VALUE")
        ir_val = int(is_rna[a].item())
        if ir_val not in (0, 1):
            raise AdapterSafeError("ERR_INVALID_IS_RNA_VALUE")

        if role in ("PSEUDO_ATOM", "UNKNOWN_SLOT"):
            # Fail closed on pseudo-atoms or unknown slots (never silently treat as padding or C1'!)
            raise AdapterSafeError("ERR_PSEUDO_OR_UNKNOWN_ATOM_SLOT")

        if role == "PADDING_SLOT":
            # Padding slot MUST have ref_mask == 0 and is_rna == 0 (never inferred solely from ref_mask==0!)
            if rm_val != 0 or ir_val != 0 or rev["is_rna"] is not False:
                raise AdapterSafeError("ERR_PADDING_SLOT_MASK_MISMATCH")
            continue

        # role == "VALID_POLYMER": ref_mask==0 means missing reference conformer (NOT padding!) -> fail closed!
        if rm_val != 1:
            raise AdapterSafeError("ERR_REF_MASK_ZERO_ON_VALID_POLYMER_ATOM")

        for ik in ("token_idx", "entity_id", "asym_id", "sym_id", "residue_index"):
            if type(rev.get(ik)) is not int:
                raise AdapterSafeError("ERR_REV_TABLE_NON_INT_FIELD")

        t_idx = int(atom_to_token[a].item())
        if t_idx < 0 or t_idx >= n_tokens or t_idx != rev["token_idx"]:
            raise AdapterSafeError("ERR_REV_TABLE_TOKEN_MISMATCH")

        tk4 = token_key4_by_idx[t_idx]
        rev_k4 = (rev["entity_id"], rev["asym_id"], rev["sym_id"], rev["residue_index"])
        if tk4 != rev_k4:
            raise AdapterSafeError("ERR_REV_TABLE_FIELD_MISMATCH")

        is_rna_feat = (ir_val == 1)
        t_rtype = token_restype_id[t_idx]
        if is_rna_feat != rev["is_rna"] or is_rna_feat != (t_rtype in RNA_RESTYPE_ID_SET):
            raise AdapterSafeError("ERR_IS_RNA_RESTYPE_MISMATCH")

        decoded_4 = decode_single_atom_name_chars_strict(atom_name_chars[a])
        if decoded_4 != rev["atom_name"].ljust(4)[:4]:
            raise AdapterSafeError("ERR_REV_TABLE_ATOM_NAME_MISMATCH")

        tokens_with_valid_atoms.add(t_idx)
        if is_rna_feat:
            observed_valid_rna_res_keys.add(tk4)
            token_seen_restype_for_key.setdefault(tk4, set()).add(t_rtype)
            if decoded_4 == C1PRIME_PADDED_4:
                c1prime_candidates.setdefault(tk4, []).append(a)

    # 5. Reject ANY orphan token (token with zero valid atoms pointing to it!) (§208.3)
    if len(tokens_with_valid_atoms) != n_tokens:
        raise AdapterSafeError("ERR_ORPHAN_TOKEN_NO_ATOMS")

    # 6. Exact 3-way keyset equality: expected == all_rna_tokens == observed_valid_rna_keys == c1prime_keys (§208.3!)
    if all_rna_token_keys != expected_rna_res_keys or observed_valid_rna_res_keys != expected_rna_res_keys:
        raise AdapterSafeError("ERR_RNA_RESIDUE_KEYSET_MISMATCH")
    if set(c1prime_candidates.keys()) != expected_rna_res_keys:
        raise AdapterSafeError("ERR_MISSING_C1PRIME_ATOM")

    # 7. Resolve EXACTLY ONE valid C1' atom per expected (entity, asym, sym, residue) and verify base identity
    resolved: Dict[Tuple[int, int, int], List[int]] = {}
    used_atoms: Set[int] = set()
    for aid in sorted(expected_by_asym.keys()):
        inst = expected_by_asym[aid]
        inst_key = (inst["entity_id"], inst["asym_id"], inst["sym_id"])
        seq: str = inst["sequence"]
        res_idxs: List[int] = inst["expected_residue_indices"]
        c1_list: List[int] = []
        for base, rid in zip(seq, res_idxs):
            key4 = (inst["entity_id"], inst["asym_id"], inst["sym_id"], rid)
            cands = c1prime_candidates[key4]
            if len(cands) != 1:
                raise AdapterSafeError("ERR_DUPLICATE_C1PRIME_ATOM")
            if token_seen_restype_for_key[key4] != {CANONICAL_RNA_BASE_TO_RESTYPE[base]}:
                raise AdapterSafeError("ERR_RESTYPE_SEQUENCE_MISMATCH")
            atom_idx = cands[0]
            if atom_idx in used_atoms:
                raise AdapterSafeError("ERR_DUPLICATE_ATOM_ASSIGNMENT")
            used_atoms.add(atom_idx)
            c1_list.append(atom_idx)
        resolved[inst_key] = c1_list

    return resolved


def build_per_copy_c1prime_restraint_plan(
    c1prime_map: Dict[Tuple[int, int, int], List[int]],
    entity_pairs: Dict[int, Sequence[Tuple[int, int, float]]],
    atom_to_asym_id: Dict[int, int],
    expected_entity_copy_counts: Dict[int, int],
) -> Dict[str, Any]:
    """Expand verified non-crossing per-entity RNA 2D pairs independently onto every RNA copy.

    Enforces:
    - exact expected copy count per RNA entity (catches missing/extra copies!);
    - zero unknown entities in entity_pairs;
    - strict non-crossing check (`i1 < i2 < j1 < j2` catches crossing pairs like (0,3)+(1,4)!);
    - strict disjoint endpoints, intra-chain-only atoms, and 0 < w <= 1.
    """
    present_copy_counts: Dict[int, int] = {}
    for eid, _aid, _sid in c1prime_map.keys():
        present_copy_counts[eid] = present_copy_counts.get(eid, 0) + 1
    if present_copy_counts != expected_entity_copy_counts:
        raise AdapterSafeError("ERR_ENTITY_COPY_COUNT_MISMATCH")

    present_entities = set(present_copy_counts.keys())
    for peid in entity_pairs.keys():
        if type(peid) is not int or peid not in present_entities:
            raise AdapterSafeError("ERR_UNKNOWN_ENTITY_IN_PAIR_PLAN")

    # Validate non-crossing & domain per entity BEFORE copy expansion!
    for eid, raw_pairs in sorted(entity_pairs.items()):
        parsed_pairs: List[Tuple[int, int, float]] = []
        used_pos: Set[int] = set()
        for pi, pj, w in raw_pairs:
            if type(pi) is not int or type(pj) is not int:
                raise AdapterSafeError("ERR_PAIR_POS_NOT_INT")
            if pi < 0 or pj < 0 or pi >= pj:
                raise AdapterSafeError("ERR_PAIR_POS_OUT_OF_RANGE")
            if not _is_real_number(w) or float(w) <= 0.0 or float(w) > 1.0:
                raise AdapterSafeError("ERR_INVALID_PAIR_WEIGHT")
            if pi in used_pos or pj in used_pos:
                raise AdapterSafeError("ERR_SHARED_OR_DUPLICATE_PAIR_ENDPOINT")
            used_pos.add(pi)
            used_pos.add(pj)
            parsed_pairs.append((pi, pj, float(w)))
        # Exact pairwise non-crossing check: forbid i1 < i2 < j1 < j2!
        for idx_a in range(len(parsed_pairs)):
            i1, j1, _ = parsed_pairs[idx_a]
            for idx_b in range(idx_a + 1, len(parsed_pairs)):
                i2, j2, _ = parsed_pairs[idx_b]
                if (i1 < i2 < j1 < j2) or (i2 < i1 < j2 < j1):
                    raise AdapterSafeError("ERR_CROSSING_RNA_PAIR_FORBIDDEN")

    copy_plans: List[Dict[str, Any]] = []
    all_pair_i: List[int] = []
    all_pair_j: List[int] = []
    all_weights: List[float] = []
    global_used_atoms: Set[int] = set()

    for inst_key in sorted(c1prime_map.keys()):
        ent_id, a_id, s_id = inst_key
        c1_atoms = c1prime_map[inst_key]
        L = len(c1_atoms)
        raw_pairs = entity_pairs.get(ent_id, [])
        copy_i: List[int] = []
        copy_j: List[int] = []
        copy_w: List[float] = []
        for pi, pj, w in raw_pairs:
            if pj >= L:
                raise AdapterSafeError("ERR_PAIR_POS_OUT_OF_RANGE")
            ai = c1_atoms[pi]
            aj = c1_atoms[pj]
            if atom_to_asym_id.get(ai) != a_id or atom_to_asym_id.get(aj) != a_id:
                raise AdapterSafeError("ERR_CROSS_CHAIN_PAIR_FORBIDDEN")
            if ai in global_used_atoms or aj in global_used_atoms:
                raise AdapterSafeError("ERR_SHARED_OR_DUPLICATE_PAIR_ENDPOINT")
            global_used_atoms.add(ai)
            global_used_atoms.add(aj)
            copy_i.append(ai)
            copy_j.append(aj)
            copy_w.append(float(w))
        copy_plans.append({
            "entity_id": ent_id, "asym_id": a_id, "sym_id": s_id,
            "pair_i": copy_i, "pair_j": copy_j, "weights": copy_w,
        })
        all_pair_i.extend(copy_i)
        all_pair_j.extend(copy_j)
        all_weights.extend(copy_w)

    return {
        "copy_plans": copy_plans,
        "pair_i": all_pair_i,
        "pair_j": all_pair_j,
        "weights": all_weights,
        "constrained_atoms_sorted": sorted(global_used_atoms),
    }


def convert_plan_lists_to_validated_tensors(
    pair_i_list: Sequence[int],
    pair_j_list: Sequence[int],
    weights_list: Sequence[float],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Explicit conversion boundary from Python plan lists to validated (long, long, float64) tensors."""
    if len(pair_i_list) != len(pair_j_list) or len(pair_i_list) != len(weights_list):
        raise AdapterSafeError("ERR_PAIR_SHAPE_MISMATCH")
    for ai, aj, w in zip(pair_i_list, pair_j_list, weights_list):
        if type(ai) is not int or type(aj) is not int:
            raise AdapterSafeError("ERR_PAIR_ATOM_NOT_INT")
        if not _is_real_number(w):
            raise AdapterSafeError("ERR_INVALID_PAIR_WEIGHT")
    ti = torch.tensor(list(pair_i_list), dtype=torch.long, device=device)
    tj = torch.tensor(list(pair_j_list), dtype=torch.long, device=device)
    tw = torch.tensor([float(w) for w in weights_list], dtype=torch.float64, device=device)
    return ti, tj, tw


def validate_explicit_atom_pair_list_no_cross_chain(
    pair_i: Sequence[int],
    pair_j: Sequence[int],
    atom_to_asym_id: Dict[int, int],
) -> None:
    if len(pair_i) != len(pair_j):
        raise AdapterSafeError("ERR_PAIR_LIST_LEN_MISMATCH")
    for ai, aj in zip(pair_i, pair_j):
        if type(ai) is not int or type(aj) is not int:
            raise AdapterSafeError("ERR_PAIR_ATOM_NOT_INT")
        if ai not in atom_to_asym_id or aj not in atom_to_asym_id:
            raise AdapterSafeError("ERR_PAIR_ATOM_UNKNOWN")
        if atom_to_asym_id[ai] != atom_to_asym_id[aj]:
            raise AdapterSafeError("ERR_CROSS_CHAIN_PAIR_FORBIDDEN")


# =============================================================================
# PART 3: EXACT FROZEN DIRECT-X0 STEP (06b6712a L95-98) & PRE/POST WRITEBACK METRICS
# =============================================================================
def _validate_all_static_params_and_triplet(
    x0: torch.Tensor,
    t_hat_scalar: Any,
    pair_i: Optional[torch.Tensor],
    pair_j: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    mu: Any,
    d_low: Any,
    d_high: Any,
    k: Any,
    delta: Any,
    eps: Any,
    t_stop: Any,
    t_max: Any,
    atom_cap: Any,
) -> int:
    """Validate EVERY tensor & scalar parameter strictly BEFORE any early return (§208.2!)."""
    if not isinstance(x0, torch.Tensor) or x0.ndim < 2 or x0.shape[-1] != 3 or not x0.dtype.is_floating_point:
        raise AdapterSafeError("ERR_INVALID_X0_TENSOR")
    if not torch.isfinite(x0).all().item():
        raise AdapterSafeError("ERR_NONFINITE_X0")

    checks = [
        ("t_hat_scalar", t_hat_scalar, lambda v: v >= 0.0),
        ("mu", mu, lambda v: v >= 0.0),
        ("d_low", d_low, lambda v: v >= 0.0),
        ("d_high", d_high, lambda v: v >= float(d_low)),
        ("k", k, lambda v: v > 0.0),
        ("delta", delta, lambda v: v > 0.0),
        ("eps", eps, lambda v: v >= 0.0),
        ("t_stop", t_stop, lambda v: v >= 0.0),
        ("t_max", t_max, lambda v: v > float(t_stop)),
        ("atom_cap", atom_cap, lambda v: v > 0.0),
    ]
    for pname, val, pred in checks:
        if not _is_real_number(val) or not pred(float(val)):
            raise AdapterSafeError(f"ERR_INVALID_PARAM_{pname.upper()}")

    provided = [pair_i is not None, pair_j is not None, weights is not None]
    if any(provided) and not all(provided):
        raise AdapterSafeError("ERR_INCOMPLETE_PAIR_TRIPLET")
    if not all(provided):
        return 0

    assert pair_i is not None and pair_j is not None and weights is not None
    if not isinstance(pair_i, torch.Tensor) or not isinstance(pair_j, torch.Tensor) or not isinstance(weights, torch.Tensor):
        raise AdapterSafeError("ERR_TRIPLET_MUST_BE_TENSORS")
    if pair_i.dtype != torch.long or pair_j.dtype != torch.long:
        raise AdapterSafeError("ERR_PAIR_INDEX_DTYPE_NOT_LONG")
    if not weights.dtype.is_floating_point or weights.dtype == torch.bool:
        raise AdapterSafeError("ERR_WEIGHTS_NOT_FLOATING_TENSOR")
    if pair_i.device != x0.device or pair_j.device != x0.device or weights.device != x0.device:
        raise AdapterSafeError("ERR_TRIPLET_DEVICE_MISMATCH")
    if pair_i.ndim != 1 or pair_j.ndim != 1 or weights.ndim != 1:
        raise AdapterSafeError("ERR_TRIPLET_NOT_1D")
    if pair_i.shape != pair_j.shape or weights.shape != pair_i.shape:
        raise AdapterSafeError("ERR_PAIR_SHAPE_MISMATCH")
    if not torch.isfinite(weights).all().item() or (weights <= 0.0).any().item() or (weights > 1.0).any().item():
        raise AdapterSafeError("ERR_INVALID_PAIR_WEIGHT")

    n_atoms = int(x0.shape[-2])
    m = int(pair_i.numel())
    if m > 0:
        if (pair_i < 0).any().item() or (pair_i >= n_atoms).any().item() or (pair_j < 0).any().item() or (pair_j >= n_atoms).any().item():
            raise AdapterSafeError("ERR_INVALID_PAIR_INDEX")
        all_idx = torch.cat([pair_i, pair_j], dim=0)
        if int(torch.unique(all_idx).numel()) != 2 * m:
            raise AdapterSafeError("ERR_SHARED_PAIR_ENDPOINT")
    return m


def rna2d_frozen_energy_and_grad_f64(
    x_flat_f64: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    weights_f64: torch.Tensor,
    *,
    d_low: float = LOCKED_D_LOW_A,
    d_high: float = LOCKED_D_HIGH_A,
    k: float = LOCKED_CAUCHY_K,
    delta: float = LOCKED_CAUCHY_DELTA_A,
    eps: float = LOCKED_DIST_EPS_A,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact frozen logarithmic flat-bottom Cauchy energy & gradient (06b6712a L95-98 & d7b1ea5b L493-499).

    x_flat_f64: [B, N_atom, 3] float64
    Returns (energy_per_sample [B], grad [B, N_atom, 3]).
    """
    xi = x_flat_f64[:, pair_i, :]  # [B, M, 3]
    xj = x_flat_f64[:, pair_j, :]  # [B, M, 3]
    diff = xi - xj
    raw_dist = torch.linalg.norm(diff, dim=-1)
    if (raw_dist < LOCKED_MIN_PAIR_DIST_A).any().item():
        raise AdapterSafeError("ERR_COINCIDENT_PAIR_ATOMS")

    dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + float(eps) * float(eps))  # [B, M]
    hi_viol = torch.clamp(dist - float(d_high), min=0.0)
    lo_viol = torch.clamp(float(d_low) - dist, min=0.0)
    viol = hi_viol + lo_viol
    dv_dr = torch.where(
        dist > float(d_high),
        torch.ones_like(dist),
        torch.where(dist < float(d_low), -torch.ones_like(dist), torch.zeros_like(dist)),
    )

    w = weights_f64[None, :]  # [1, M]
    d2 = float(delta) * float(delta)
    # Exact frozen formula: 0.5 * w * k * delta^2 * log1p((v/delta)^2)
    energy_per_sample = torch.sum(0.5 * w * float(k) * d2 * torch.log1p((viol * viol) / d2), dim=-1)  # [B]
    dE_dv = (w * float(k) * viol) / (1.0 + (viol * viol) / d2)
    dE_dr = dE_dv * dv_dr
    coeff = (dE_dr / dist).unsqueeze(-1)
    g_i = coeff * diff  # [B, M, 3]

    grad = torch.zeros_like(x_flat_f64)
    grad[:, pair_i, :] = g_i
    grad[:, pair_j, :] = -g_i
    return energy_per_sample, grad


def apply_rna2d_direct_x0_step_torch(
    x0: torch.Tensor,
    t_hat_scalar: Any,
    pair_i: Optional[torch.Tensor],
    pair_j: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    mu: Any,
    *,
    d_low: Any = LOCKED_D_LOW_A,
    d_high: Any = LOCKED_D_HIGH_A,
    k: Any = LOCKED_CAUCHY_K,
    delta: Any = LOCKED_CAUCHY_DELTA_A,
    eps: Any = LOCKED_DIST_EPS_A,
    t_stop: Any = LOCKED_T_STOP_A,
    t_max: Any = LOCKED_T_MAX_A,
    atom_cap: Any = LOCKED_ATOM_CAP_A,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Non-mutating zero-VJP FP64 flat-bottom Cauchy direct-x0 step matching 06b6712a & d7b1ea5b.

    Validates ALL static parameters & tensor triplet BEFORE any early return.
    Measures & returns BOTH pre-writeback FP64 proposed metrics AND post-writeback FP32 realized metrics!
    """
    m = _validate_all_static_params_and_triplet(
        x0, t_hat_scalar, pair_i, pair_j, weights, mu, d_low, d_high, k, delta, eps, t_stop, t_max, atom_cap
    )

    is_active = (float(t_hat_scalar) > float(t_stop)) and (float(t_hat_scalar) <= float(t_max))
    if float(mu) == 0.0 or (not is_active) or m == 0:
        B = int(x0.reshape(-1, x0.shape[-2], 3).shape[0])
        return x0, {
            "active": False,
            "energy_before_per_sample": [0.0] * B,
            "energy_after_per_sample": [0.0] * B,
            "fp64_max_disp": 0.0,
            "fp64_n_gt_cap": 0,
            "fp64_net_force": 0.0,
            "fp64_origin_torque": 0.0,
            "fp64_centered_torque": 0.0,
            "fp64_cum_disp": 0.0,
            "fp32_max_disp": 0.0,
            "fp32_n_gt_cap": 0,
            "fp32_net_force": 0.0,
            "fp32_origin_torque": 0.0,
            "fp32_centered_torque": 0.0,
            "fp32_cum_disp": 0.0,
            "coord_scale_max_abs": 0.0,
            "n_capped_atom_events": 0,
            "n_constrained_atom_events": 0,
        }

    assert pair_i is not None and pair_j is not None and weights is not None
    with torch.no_grad():
        orig_shape = x0.shape
        n_atoms = int(orig_shape[-2])
        x_in_flat_raw = x0.detach().reshape(-1, n_atoms, 3)
        x_flat_f64 = x_in_flat_raw.to(dtype=torch.float64)
        B = int(x_flat_f64.shape[0])
        w_f64 = weights.detach().to(dtype=torch.float64)

        e_before, grad = rna2d_frozen_energy_and_grad_f64(
            x_flat_f64, pair_i, pair_j, w_f64,
            d_low=float(d_low), d_high=float(d_high), k=float(k), delta=float(delta), eps=float(eps),
        )
        raw_step = -float(mu) * grad
        norms = torch.linalg.norm(raw_step, dim=-1, keepdim=True)  # [B, N_atom, 1]
        capped_mask = (norms.squeeze(-1) > float(atom_cap))
        scale = torch.clamp(float(atom_cap) / torch.clamp(norms, min=1e-30), max=1.0)
        dx_f64 = raw_step * scale
        x_new_f64 = x_flat_f64 + dx_f64

        # Cast back to input dtype (FP32) and compute REALIZED post-writeback displacement in FP64 (§208.4!)
        x_out = x_new_f64.reshape(orig_shape).to(dtype=x0.dtype)
        x_out_flat_f64 = x_out.detach().reshape(-1, n_atoms, 3).to(dtype=torch.float64)
        dx_realized_f64 = x_out_flat_f64 - x_flat_f64

        # Evaluate post-step energy on REALIZED output coordinates!
        e_after, _ = rna2d_frozen_energy_and_grad_f64(
            x_out_flat_f64, pair_i, pair_j, w_f64,
            d_low=float(d_low), d_high=float(d_high), k=float(k), delta=float(delta), eps=float(eps),
        )

        # Compute pre-writeback FP64 proposed metrics vs post-writeback FP32 realized metrics
        constrained_idx = torch.cat([pair_i, pair_j], dim=0)
        centroid = x_flat_f64[:, constrained_idx, :].mean(dim=1, keepdim=True)  # [B, 1, 3]
        x_centered = x_flat_f64 - centroid

        def _disp_metrics(dx_t: torch.Tensor) -> Tuple[float, int, float, float, float, float]:
            mags = torch.linalg.norm(dx_t, dim=-1)  # [B, N_atom]
            max_d = float(mags.max().item())
            n_gt = int((mags > float(atom_cap)).sum().item())
            cum_d = float(mags.sum().item())
            net_f = float(torch.linalg.norm(dx_t.sum(dim=1), dim=-1).max().item())
            orig_trq = float(torch.linalg.norm(torch.linalg.cross(x_flat_f64, dx_t, dim=-1).sum(dim=1), dim=-1).max().item())
            cent_trq = float(torch.linalg.norm(torch.linalg.cross(x_centered, dx_t, dim=-1).sum(dim=1), dim=-1).max().item())
            return max_d, n_gt, net_f, orig_trq, cent_trq, cum_d

        f64_max, f64_ngt, f64_nf, f64_ot, f64_ct, f64_cum = _disp_metrics(dx_f64)
        f32_max, f32_ngt, f32_nf, f32_ot, f32_ct, f32_cum = _disp_metrics(dx_realized_f64)

        return x_out, {
            "active": True,
            "energy_before_per_sample": [float(v) for v in e_before.tolist()],
            "energy_after_per_sample": [float(v) for v in e_after.tolist()],
            "fp64_max_disp": f64_max,
            "fp64_n_gt_cap": f64_ngt,
            "fp64_net_force": f64_nf,
            "fp64_origin_torque": f64_ot,
            "fp64_centered_torque": f64_ct,
            "fp64_cum_disp": f64_cum,
            "fp32_max_disp": f32_max,
            "fp32_n_gt_cap": f32_ngt,
            "fp32_net_force": f32_nf,
            "fp32_origin_torque": f32_ot,
            "fp32_centered_torque": f32_ct,
            "fp32_cum_disp": f32_cum,
            "coord_scale_max_abs": float(x_flat_f64.abs().max().item()),
            "n_capped_atom_events": int(capped_mask.sum().item()),
            "n_constrained_atom_events": int(B * 2 * m),
        }


class DummyLinearDenoiseNet:
    """Weight-free deterministic denoiser stub replacing Protenix.diffusion_module for CPU pre-audit."""

    def __init__(self, target_coords: torch.Tensor) -> None:
        self._target = target_coords.detach().clone()
        self.call_trace: List[Dict[str, Any]] = []

    def __call__(
        self,
        *,
        x_noisy: torch.Tensor,
        t_hat_noise_level: torch.Tensor,
        input_feature_dict: Dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: Optional[torch.Tensor],
        pair_z: Optional[torch.Tensor],
        p_lm: Optional[torch.Tensor],
        c_l: Optional[torch.Tensor],
        chunk_size: Optional[int] = None,
        inplace_safe: bool = False,
        enable_efficient_fusion: bool = False,
    ) -> torch.Tensor:
        with torch.no_grad():
            alpha = 1.0 / (1.0 + 0.05 * t_hat_noise_level[..., None, None])
            cond_bias = s_inputs.mean() * 0.0
            x0_pred = (1.0 - alpha) * x_noisy + alpha * self._target.to(device=x_noisy.device, dtype=x_noisy.dtype) + cond_bias
            self.call_trace.append({
                "x_noisy_sha256": _tensor_fingerprint(x_noisy)["bytes_sha256"],
                "t_hat_sha256": _tensor_fingerprint(t_hat_noise_level)["bytes_sha256"],
                "x0_raw_sha256": _tensor_fingerprint(x0_pred)["bytes_sha256"],
                "t_hat_scalar": float(t_hat_noise_level.reshape(-1)[0].item()),
                "chunk_n_sample": int(x_noisy.shape[-3]),
            })
            return x0_pred


class Card5Rna2DDirectX0DenoiseWrapper:
    """Zero-VJP direct-x0 wrapper plugging into unmodified frozen protenix.model.generator.sample_diffusion."""

    def __init__(
        self,
        base_denoise_net: Callable[..., torch.Tensor],
        restraint_plan: Dict[str, Any],
        mu: float,
    ) -> None:
        self._base = base_denoise_net
        self._pair_i_list: List[int] = list(restraint_plan["pair_i"])
        self._pair_j_list: List[int] = list(restraint_plan["pair_j"])
        self._weights_list: List[float] = list(restraint_plan["weights"])
        self._constrained_set: Set[int] = set(restraint_plan["constrained_atoms_sorted"])
        self._mu = float(mu)
        self.step_records: List[Dict[str, Any]] = []
        self.non_constrained_max_disp = 0.0

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise AdapterSafeError("ERR_ZERO_VJP_REQUIRES_NO_GRAD")
        x_noisy: torch.Tensor = kwargs["x_noisy"]
        t_hat: torch.Tensor = kwargs["t_hat_noise_level"]
        pre_x_noisy_sha = _tensor_fingerprint(x_noisy)["bytes_sha256"]
        pre_t_hat_sha = _tensor_fingerprint(t_hat)["bytes_sha256"]

        x0_raw = self._base(**kwargs)
        if x0_raw.requires_grad:
            raise AdapterSafeError("ERR_ZERO_VJP_X0_REQUIRES_GRAD")
        if _tensor_fingerprint(x_noisy)["bytes_sha256"] != pre_x_noisy_sha:
            raise AdapterSafeError("ERR_BASE_DENOISER_MUTATED_X_NOISY")
        if _tensor_fingerprint(t_hat)["bytes_sha256"] != pre_t_hat_sha:
            raise AdapterSafeError("ERR_BASE_DENOISER_MUTATED_THAT")

        t_flat = t_hat.detach().cpu().reshape(-1)
        if t_flat.numel() == 0 or not torch.isfinite(t_flat).all().item():
            raise AdapterSafeError("ERR_INVALID_THAT_TENSOR")
        t_scalar = float(t_flat[0].item())
        if not torch.allclose(t_flat, torch.full_like(t_flat, t_scalar), atol=0.0, rtol=0.0):
            raise AdapterSafeError("ERR_NONUNIFORM_THAT_IN_CHUNK")

        pi_t, pj_t, w_t = convert_plan_lists_to_validated_tensors(
            self._pair_i_list, self._pair_j_list, self._weights_list, device=x0_raw.device
        )
        rng_pre = _rng_state_digest()
        x0_guided, stats = apply_rna2d_direct_x0_step_torch(
            x0=x0_raw,
            t_hat_scalar=t_scalar,
            pair_i=pi_t,
            pair_j=pj_t,
            weights=w_t,
            mu=self._mu,
        )
        rng_post = _rng_state_digest()
        if rng_post != rng_pre:
            raise AdapterSafeError("ERR_GUIDANCE_CONSUMED_RNG")

        n_atoms = int(x0_raw.shape[-2])
        non_c = [a for a in range(n_atoms) if a not in self._constrained_set]
        if non_c:
            nc_diff = float((x0_guided[..., non_c, :] - x0_raw[..., non_c, :]).abs().max().item())
            if nc_diff != 0.0:
                raise AdapterSafeError("ERR_NON_CONSTRAINED_ATOM_MOVED")
            if nc_diff > self.non_constrained_max_disp:
                self.non_constrained_max_disp = nc_diff

        self.step_records.append({
            "t_hat_scalar": t_scalar,
            "chunk_n_sample": int(x0_raw.shape[-3]),
            "x0_out_sha256": _tensor_fingerprint(x0_guided)["bytes_sha256"],
            **stats,
        })
        return x0_guided


# =============================================================================
# INDEPENDENT DECLARATIVE MINI-RNP LAYOUT BUILDERS (ZERO SHARED RECORD LIST! §208.3)
# =============================================================================
DECLARATIVE_CHAIN_SPECS: List[Dict[str, Any]] = [
    {"mol_type": "protein", "entity_id": 1, "asym_id": 1, "sym_id": 0, "residues": ["ALA", "GLY", "SER", "VAL", "LEU", "LYS"], "atoms_per_res": ["N", "CA"]},
    {"mol_type": "rna", "entity_id": 2, "asym_id": 2, "sym_id": 0, "residues": ["G", "G", "G", "C", "U", "A"], "atoms_per_res": ["P", "C1'"]},
    {"mol_type": "rna", "entity_id": 2, "asym_id": 3, "sym_id": 1, "residues": ["G", "G", "G", "C", "U", "A"], "atoms_per_res": ["P", "C1'"]},
]
N_PADDING_SLOTS = 6


def build_forward_protenix_features_from_spec(
    chain_specs: Sequence[Dict[str, Any]],
    n_padding_slots: int,
    *,
    reverse_token_and_atom_order: bool = False,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Independent forward tensor builder reading ONLY declarative chain specs (NO shared reverse table!)."""
    tok_entity: List[int] = []
    tok_asym: List[int] = []
    tok_sym: List[int] = []
    tok_res: List[int] = []
    tok_rtype: List[int] = []
    tok_atoms: List[List[Tuple[str, bool, int, int]]] = []  # (aname, is_rna, asym_id, res_id)

    for ch in chain_specs:
        is_r = (ch["mol_type"] == "rna")
        for r_idx, rname in enumerate(ch["residues"], start=1):
            tok_entity.append(int(ch["entity_id"]))
            tok_asym.append(int(ch["asym_id"]))
            tok_sym.append(int(ch["sym_id"]))
            tok_res.append(r_idx)
            rt = CANONICAL_RNA_BASE_TO_RESTYPE[rname] if is_r else int(ptx_const.PRO_STD_RESIDUES[rname])
            tok_rtype.append(rt)
            tok_atoms.append([(an, is_r, int(ch["asym_id"]), r_idx) for an in ch["atoms_per_res"]])

    n_tokens = len(tok_entity)
    a_tok: List[int] = []
    a_name: List[str] = []
    a_rna: List[int] = []
    a_mask: List[int] = []
    a_coord_meta: List[Tuple[bool, int, int, str]] = []
    for t_orig, alist in enumerate(tok_atoms):
        t_final = (n_tokens - 1 - t_orig) if reverse_token_and_atom_order else t_orig
        for an, is_r, aid, rid in alist:
            a_tok.append(t_final)
            a_name.append(an)
            a_rna.append(1 if is_r else 0)
            a_mask.append(1)
            a_coord_meta.append((is_r, aid, rid, an))

    if reverse_token_and_atom_order:
        tok_entity.reverse()
        tok_asym.reverse()
        tok_sym.reverse()
        tok_res.reverse()
        tok_rtype.reverse()
        a_tok.reverse()
        a_name.reverse()
        a_rna.reverse()
        a_mask.reverse()
        a_coord_meta.reverse()

    for _ in range(n_padding_slots):
        a_tok.append(0)
        a_name.append("    ")
        a_rna.append(0)
        a_mask.append(0)
        a_coord_meta.append((False, 0, 0, "    "))

    n_atoms = len(a_tok)
    restype_oh = torch.zeros((n_tokens, 32), dtype=torch.int64)
    for t_i, rt in enumerate(tok_rtype):
        restype_oh[t_i, rt] = 1

    feat = {
        "atom_to_token_idx": torch.tensor(a_tok, dtype=torch.int64),
        "ref_mask": torch.tensor(a_mask, dtype=torch.int64),
        "is_rna": torch.tensor(a_rna, dtype=torch.int64),
        "ref_atom_name_chars": encode_ref_atom_name_chars_static(a_name),
        "token_index": torch.arange(n_tokens, dtype=torch.int64),
        "entity_id": torch.tensor(tok_entity, dtype=torch.int64),
        "asym_id": torch.tensor(tok_asym, dtype=torch.int64),
        "sym_id": torch.tensor(tok_sym, dtype=torch.int64),
        "residue_index": torch.tensor(tok_res, dtype=torch.int64),
        "restype": restype_oh,
    }

    # Deterministic dummy target coords (spread RNA chains so (0,4)=32 A, (1,3)=16 A > 11.4 A!)
    gen = torch.Generator(device="cpu").manual_seed(12345)
    target_coords = torch.randn((n_atoms, 3), generator=gen, dtype=torch.float32) * 18.0
    for idx, (is_r, aid, rid, an) in enumerate(a_coord_meta):
        if is_r:
            y_off = 0.0 if aid == 2 else 40.0
            z_off = 0.0 if an == "C1'" else 2.5
            target_coords[idx] = torch.tensor([8.0 * rid, y_off, z_off], dtype=torch.float32)

    return feat, target_coords


def build_independent_reverse_table_from_manifest(
    chain_specs: Sequence[Dict[str, Any]],
    n_padding_slots: int,
    *,
    reverse_token_and_atom_order: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """Independently derived atom->token->chain reverse table from declarative manifest (NO shared feature dict!)."""
    # Compute total polymer tokens & atoms independently by counting residue lengths
    total_tokens = sum(len(ch["residues"]) for ch in chain_specs)
    polymer_entries: List[Dict[str, Any]] = []
    running_tok = 0
    for ch in chain_specs:
        is_r = (ch["mol_type"] == "rna")
        for r_pos in range(1, len(ch["residues"]) + 1):
            t_mapped = (total_tokens - 1 - running_tok) if reverse_token_and_atom_order else running_tok
            for an in ch["atoms_per_res"]:
                polymer_entries.append({
                    "token_idx": t_mapped,
                    "entity_id": int(ch["entity_id"]),
                    "asym_id": int(ch["asym_id"]),
                    "sym_id": int(ch["sym_id"]),
                    "residue_index": r_pos,
                    "atom_name": str(an),
                    "is_rna": bool(is_r),
                    "atom_slot_role": "VALID_POLYMER",
                })
            running_tok += 1

    if reverse_token_and_atom_order:
        # Order matches reversed polymer atom ordering
        polymer_entries = list(reversed(polymer_entries))

    rev_table: Dict[int, Dict[str, Any]] = {}
    for a_idx, row in enumerate(polymer_entries):
        rev_table[a_idx] = row
    base_pad = len(polymer_entries)
    for p_off in range(n_padding_slots):
        rev_table[base_pad + p_off] = {
            "token_idx": 0, "entity_id": 0, "asym_id": 0, "sym_id": 0, "residue_index": 0,
            "atom_name": "    ", "is_rna": False, "atom_slot_role": "PADDING_SLOT",
        }
    return rev_table


# =============================================================================
# LOOP-COMPLETE VERIFIED ATOMIC WRITER
# =============================================================================
def write_json_atomic_verified(out_path: Path, obj: Dict[str, Any]) -> str:
    if out_path.exists() or out_path.is_symlink():
        raise AdapterSafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gate2_preaudit_v2_", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    replaced = False
    try:
        view = memoryview(payload)
        written = 0
        total = len(payload)
        while written < total:
            n = os.write(fd, bytes(view[written:]))
            if n <= 0:
                raise AdapterSafeError("ERR_ATOMIC_WRITE_FAILED")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        tmp_bytes = tmp_path.read_bytes()
        if len(tmp_bytes) != total or hashlib.sha256(tmp_bytes).hexdigest() != expected_sha:
            raise AdapterSafeError("ERR_ATOMIC_TMP_VERIFY_MISMATCH")
        os.replace(str(tmp_path), str(out_path))
        replaced = True
        final_bytes = out_path.read_bytes()
        if len(final_bytes) != total or hashlib.sha256(final_bytes).hexdigest() != expected_sha:
            raise AdapterSafeError("ERR_ATOMIC_FINAL_VERIFY_MISMATCH")
        return expected_sha
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if replaced and out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        raise


# =============================================================================
# FULL ZERO-DATA CPU PRE-AUDIT RUNNER v2
# =============================================================================
def run_gate2_adapter_preaudit_v2() -> Dict[str, Any]:
    net_blocked = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    if not net_blocked:
        raise AdapterSafeError("ERR_NETWORK_NOT_BLOCKED")

    # 1. Source provenance & post-import sys.modules snapshot
    prov = audit_protenix_source_provenance()

    # 2. Native 201-pt FP32 schedule audit (822be0a1 & 05f6e75a)
    sched_audit = audit_native_201_fp32_schedule()

    # 3. Direct mathematical parity against frozen Gate 0 synth_v3 (d7b1ea5b) + central finite diff (§208.2!)
    g0_mod = _load_frozen_gate0_synth_v3_module()
    parity_cases: Dict[str, Any] = {}
    pi_1 = torch.tensor([0], dtype=torch.long)
    pj_1 = torch.tensor([1], dtype=torch.long)
    w_1 = torch.tensor([1.0], dtype=torch.float64)

    for cname, d_val, mu_val in [
        ("lower_7p0_mu0p1", 7.0, 0.1),
        ("lower_boundary_9p8", 9.8, 1.5),
        ("flat_interior_10p6", 10.6, 1.5),
        ("upper_boundary_11p4", 11.4, 1.5),
        ("upper_12p0_mu0p1_uncapped", 12.0, 0.1),
        ("upper_12p0_mu1p5_capped", 12.0, 1.5),
        ("upper_25p0_mu1p5_capped", 25.0, 1.5),
    ]:
        x_2 = torch.tensor([[0.0, 0.0, 0.0], [d_val, 0.0, 0.0]], dtype=torch.float64)
        e_ref, g_ref = g0_mod.rna2d_flat_bottom_cauchy_energy_and_grad(x_2, pi_1, pj_1, w_1)
        x_ref_new, st_ref = g0_mod.apply_rna2d_direct_x0_step(x_2, pi_1, pj_1, w_1, mu_2d=mu_val, t_hat=10.0, cap_atom_A=LOCKED_ATOM_CAP_A)

        e_v2, g_v2 = rna2d_frozen_energy_and_grad_f64(x_2.unsqueeze(0), pi_1, pj_1, w_1)
        x_v2_new, st_v2 = apply_rna2d_direct_x0_step_torch(x_2.unsqueeze(0), 10.0, pi_1, pj_1, w_1, mu=mu_val, atom_cap=LOCKED_ATOM_CAP_A)

        e_diff = abs(float(e_v2[0].item()) - float(e_ref.item()))
        g_diff = float((g_v2[0] - g_ref).abs().max().item())
        x_diff = float((x_v2_new[0] - x_ref_new).abs().max().item())
        assert e_diff < 1e-14 and g_diff < 1e-14 and x_diff < 1e-14

        parity_cases[cname] = {
            "energy_f64": round(float(e_v2[0].item()), 9),
            "disp_f64": round(float(st_v2["fp64_max_disp"]), 9),
            "energy_diff_vs_d7b1ea5b": e_diff,
            "grad_diff_vs_d7b1ea5b": g_diff,
            "x_new_diff_vs_d7b1ea5b": x_diff,
        }

    # Verify Codex #1 §208.2 exact reference values at d=12, w=1!
    assert abs(parity_cases["upper_12p0_mu0p1_uncapped"]["energy_f64"] - 0.356009743) < 1e-8
    assert abs(parity_cases["upper_12p0_mu0p1_uncapped"]["disp_f64"] - 0.117359413) < 1e-8
    assert abs(parity_cases["upper_12p0_mu1p5_capped"]["disp_f64"] - 0.5) < 1e-12

    # Central finite-difference check on lower (d=7.0), upper (d=12.0), and off-axis 3D vector (h=1e-5)
    fd_checks: Dict[str, float] = {}
    for fd_name, x_base in [
        ("d_7p0_axis", torch.tensor([[0.1, -0.2, 0.3], [7.1, -0.2, 0.3]], dtype=torch.float64)),
        ("d_12p0_axis", torch.tensor([[0.1, -0.2, 0.3], [12.1, -0.2, 0.3]], dtype=torch.float64)),
        ("off_axis_3d_upper", torch.tensor([[0.5, -1.2, 0.7], [8.5, 6.8, -7.3]], dtype=torch.float64)),
        ("off_axis_3d_lower", torch.tensor([[0.5, -1.2, 0.7], [4.5, 2.8, -3.3]], dtype=torch.float64)),
    ]:
        h = 1e-5
        _, g_an = rna2d_frozen_energy_and_grad_f64(x_base.unsqueeze(0), pi_1, pj_1, w_1)
        g_num = torch.zeros_like(x_base)
        for ai in range(2):
            for c in range(3):
                xp = x_base.clone(); xp[ai, c] += h
                xm = x_base.clone(); xm[ai, c] -= h
                ep, _ = rna2d_frozen_energy_and_grad_f64(xp.unsqueeze(0), pi_1, pj_1, w_1)
                em, _ = rna2d_frozen_energy_and_grad_f64(xm.unsqueeze(0), pi_1, pj_1, w_1)
                g_num[ai, c] = (ep[0] - em[0]) / (2.0 * h)
        fd_err = float((g_an[0] - g_num).abs().max().item())
        assert fd_err < 1e-9
        fd_checks[fd_name] = fd_err

    # Batched multi-sample parity against d7b1ea5b (5 samples x 2 pairs)
    bgen = torch.Generator(device="cpu").manual_seed(999)
    x_bat = torch.randn((5, 6, 3), generator=bgen, dtype=torch.float64) * 10.0
    pi_b = torch.tensor([0, 2], dtype=torch.long)
    pj_b = torch.tensor([1, 3], dtype=torch.long)
    w_b = torch.tensor([0.9, 0.75], dtype=torch.float64)
    xb_v2, _ = apply_rna2d_direct_x0_step_torch(x_bat, 10.0, pi_b, pj_b, w_b, mu=1.5, atom_cap=LOCKED_ATOM_CAP_A)
    max_bat_diff = 0.0
    for s_i in range(5):
        xs_ref, _ = g0_mod.apply_rna2d_direct_x0_step(x_bat[s_i], pi_b, pj_b, w_b, mu_2d=1.5, t_hat=10.0, cap_atom_A=LOCKED_ATOM_CAP_A)
        max_bat_diff = max(max_bat_diff, float((xb_v2[s_i] - xs_ref).abs().max().item()))
    assert max_bat_diff < 1e-14

    # Near-coincident rejection (< 1e-6 A)
    coinc_err = ""
    try:
        apply_rna2d_direct_x0_step_torch(
            torch.tensor([[[0.0, 0.0, 0.0], [5e-7, 0.0, 0.0]]], dtype=torch.float64),
            10.0, pi_1, pj_1, w_1, mu=1.5,
        )
    except AdapterSafeError as e:
        coinc_err = e.code
    assert coinc_err == "ERR_COINCIDENT_PAIR_ATOMS"

    # Full optional-parameter & triplet validation BEFORE early return (even at mu=0, t=1!) (§208.2!)
    def _expect_err(fn: Callable[[], Any]) -> str:
        try:
            fn()
            return "UNEXPECTED_PASS"
        except AdapterSafeError as e:
            return e.code

    x_ok = torch.zeros((2, 6, 3), dtype=torch.float32)
    param_early_neg: Dict[str, str] = {
        "mu0_t1_k_zero": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, k=0)),
        "mu0_t1_delta_zero": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, delta=0)),
        "mu0_t1_d_low_99": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, d_low=99.0)),
        "mu0_t1_t_stop_nan": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, t_stop=float("nan"))),
        "mu0_t1_k_bool_true": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, k=True)),
        "mu0_t1_t_max_le_t_stop": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, t_stop=2.0, t_max=1.5)),
        "mu0_t1_eps_neg": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, eps=-1e-8)),
        "mu0_t1_cap_zero": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, w_1, mu=0.0, atom_cap=0.0)),
        "mu0_t1_partial_triplet": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, None, w_1, mu=0.0)),
        "mu0_t1_shape_mismatch": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, torch.tensor([1, 2], dtype=torch.long), w_1, mu=0.0)),
        "mu0_t1_float_pair_index": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, torch.tensor([0.0]), pj_1, w_1, mu=0.0)),
        "mu0_t1_bool_weights": _expect_err(lambda: apply_rna2d_direct_x0_step_torch(x_ok, 1.0, pi_1, pj_1, torch.tensor([True]), mu=0.0)),
    }
    assert all(v != "UNEXPECTED_PASS" for v in param_early_neg.values())

    # 4. Adapter positive (independently built forward vs reverse + permuted) & ALL 20 negative tests (§208.3!)
    feat_ord, target_ord = build_forward_protenix_features_from_spec(DECLARATIVE_CHAIN_SPECS, N_PADDING_SLOTS, reverse_token_and_atom_order=False)
    rev_ord = build_independent_reverse_table_from_manifest(DECLARATIVE_CHAIN_SPECS, N_PADDING_SLOTS, reverse_token_and_atom_order=False)
    expected_rna_instances = [
        {"entity_id": 2, "asym_id": 2, "sym_id": 0, "sequence": "GGGCUA", "expected_residue_indices": [1, 2, 3, 4, 5, 6]},
        {"entity_id": 2, "asym_id": 3, "sym_id": 1, "sequence": "GGGCUA", "expected_residue_indices": [1, 2, 3, 4, 5, 6]},
    ]
    entity_pairs = {2: [(0, 4, 0.90), (1, 3, 0.80)]}
    expected_copy_counts = {2: 2}

    c1_map = extract_and_validate_protenix_rna_c1prime_map(feat_ord, expected_rna_instances, rev_ord)
    atom_to_asym = {a: r["asym_id"] for a, r in rev_ord.items() if r["atom_slot_role"] == "VALID_POLYMER"}
    plan = build_per_copy_c1prime_restraint_plan(c1_map, entity_pairs, atom_to_asym, expected_copy_counts)
    assert len(plan["copy_plans"]) == 2 and len(plan["pair_i"]) == 4

    # Independent permuted-order test
    feat_prm, target_prm = build_forward_protenix_features_from_spec(DECLARATIVE_CHAIN_SPECS, N_PADDING_SLOTS, reverse_token_and_atom_order=True)
    rev_prm = build_independent_reverse_table_from_manifest(DECLARATIVE_CHAIN_SPECS, N_PADDING_SLOTS, reverse_token_and_atom_order=True)
    c1_map_prm = extract_and_validate_protenix_rna_c1prime_map(feat_prm, expected_rna_instances, rev_prm)
    for ik in sorted(c1_map.keys()):
        assert torch.equal(target_ord[c1_map[ik]], target_prm[c1_map_prm[ik]])

    a_c1_0 = c1_map[(2, 2, 0)][0]
    a_c1_copy1 = c1_map[(2, 3, 1)][2]
    neg_tests: Dict[str, str] = {}

    # N1: bool True replacing int 1 in reverse table
    rev_bool = {k: v for k, v in rev_ord.items() if k != 1}
    rev_bool[True] = dict(rev_ord[1])  # type: ignore[index]
    neg_tests["N1_bool_key_true_replacing_int_1"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(feat_ord, expected_rna_instances, rev_bool))

    # N2: incomplete keyset
    rev_miss = {k: v for k, v in rev_ord.items() if k != len(rev_ord) - 1}
    neg_tests["N2_incomplete_reverse_table_keyset"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(feat_ord, expected_rna_instances, rev_miss))

    # N3: missing C1' atom
    f_n3 = {k: v.clone() for k, v in feat_ord.items()}; r_n3 = copy.deepcopy(rev_ord)
    f_n3["ref_atom_name_chars"][a_c1_0] = encode_ref_atom_name_chars_static(["C2'"])[0]; r_n3[a_c1_0]["atom_name"] = "C2'"
    neg_tests["N3_missing_c1prime_atom"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n3, expected_rna_instances, r_n3))

    # N4: duplicate C1' atom
    f_n4 = {k: v.clone() for k, v in feat_ord.items()}; r_n4 = copy.deepcopy(rev_ord)
    f_n4["ref_atom_name_chars"][a_c1_0 - 1] = encode_ref_atom_name_chars_static(["C1'"])[0]; r_n4[a_c1_0 - 1]["atom_name"] = "C1'"
    neg_tests["N4_duplicate_c1prime_atom"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n4, expected_rna_instances, r_n4))

    # N5: missing whole second RNA copy (features & rev have only protein + copy 0, expected expects copy 0 & copy 1!)
    f_n5, _ = build_forward_protenix_features_from_spec(DECLARATIVE_CHAIN_SPECS[:2], N_PADDING_SLOTS)
    r_n5 = build_independent_reverse_table_from_manifest(DECLARATIVE_CHAIN_SPECS[:2], N_PADDING_SLOTS)
    neg_tests["N5_missing_whole_second_rna_copy"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n5, expected_rna_instances, r_n5))

    # N6a: wrong-chain same-sequence multi-copy feat mismatch
    f_n6 = {k: v.clone() for k, v in feat_ord.items()}
    f_n6["asym_id"][int(f_n6["atom_to_token_idx"][c1_map[(2, 3, 1)][0]].item())] = 2
    neg_tests["N6a_wrong_chain_same_seq_multicopy_feat_mismatch"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n6, expected_rna_instances, rev_ord))

    # N6b: explicit cross-chain pair between identical copies
    neg_tests["N6b_cross_chain_pair_between_identical_copies"] = _expect_err(lambda: validate_explicit_atom_pair_list_no_cross_chain([c1_map[(2, 2, 0)][0]], [c1_map[(2, 3, 1)][4]], atom_to_asym))

    # N7: swapped base restype mismatch
    f_n7 = {k: v.clone() for k, v in feat_ord.items()}
    t0 = int(f_n7["atom_to_token_idx"][a_c1_0].item())
    f_n7["restype"][t0] = 0; f_n7["restype"][t0, CANONICAL_RNA_BASE_TO_RESTYPE["U"]] = 1
    neg_tests["N7_swapped_base_restype_sequence_mismatch"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n7, expected_rna_instances, rev_ord))

    # N8a: padding slot masks copy 1 C1'
    f_n8a = {k: v.clone() for k, v in feat_ord.items()}; r_n8a = copy.deepcopy(rev_ord)
    f_n8a["ref_mask"][a_c1_copy1] = 0; f_n8a["is_rna"][a_c1_copy1] = 0
    r_n8a[a_c1_copy1]["atom_slot_role"] = "PADDING_SLOT"; r_n8a[a_c1_copy1]["is_rna"] = False
    neg_tests["N8a_padding_slot_masks_copy1_c1prime"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n8a, expected_rna_instances, r_n8a))

    # N8b: ref_mask=0 on VALID_POLYMER C1' (NOT padding -> ref_mask separation §208.3!)
    f_n8b = {k: v.clone() for k, v in feat_ord.items()}
    f_n8b["ref_mask"][a_c1_copy1] = 0
    neg_tests["N8b_ref_mask_zero_on_valid_polymer_c1prime"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n8b, expected_rna_instances, rev_ord))

    # N9: non-one-hot atom_name_chars
    f_n9 = {k: v.clone() for k, v in feat_ord.items()}; f_n9["ref_atom_name_chars"][a_c1_0, 0, :] = 0
    neg_tests["N9_non_onehot_ref_atom_name_chars"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n9, expected_rna_instances, rev_ord))

    # N10: is_rna disagrees with protein restype
    f_n10 = {k: v.clone() for k, v in feat_ord.items()}; r_n10 = copy.deepcopy(rev_ord)
    f_n10["is_rna"][0] = 1; r_n10[0]["is_rna"] = True
    neg_tests["N10_is_rna_vs_protein_restype_mismatch"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n10, expected_rna_instances, r_n10))

    # N11 (§208.3 Codex #1 exact 6+6 vs 5+5 counterexample!): extra residue in features vs expected!
    expected_5_5 = [
        {"entity_id": 2, "asym_id": 2, "sym_id": 0, "sequence": "GGGCU", "expected_residue_indices": [1, 2, 3, 4, 5]},
        {"entity_id": 2, "asym_id": 3, "sym_id": 1, "sequence": "GGGCU", "expected_residue_indices": [1, 2, 3, 4, 5]},
    ]
    neg_tests["N11_extra_residue_6v5_in_copy_caught"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(feat_ord, expected_5_5, rev_ord))

    # N12 (§208.3): orphan RNA token with zero valid atoms!
    f_n12 = {k: v.clone() for k, v in feat_ord.items()}; r_n12 = copy.deepcopy(rev_ord)
    # Mark both atoms of last token (tok 17) as PADDING_SLOT so tok 17 is orphaned!
    for a, row in r_n12.items():
        if row["atom_slot_role"] == "VALID_POLYMER" and row["token_idx"] == 17:
            f_n12["ref_mask"][a] = 0; f_n12["is_rna"][a] = 0; row["atom_slot_role"] = "PADDING_SLOT"; row["is_rna"] = False
    neg_tests["N12_orphan_rna_token_no_atoms"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(f_n12, expected_rna_instances, r_n12))

    # N13 (§208.3): same-entity copy sequence mismatch!
    expected_incons = [
        {"entity_id": 2, "asym_id": 2, "sym_id": 0, "sequence": "GGGCUA", "expected_residue_indices": [1, 2, 3, 4, 5, 6]},
        {"entity_id": 2, "asym_id": 3, "sym_id": 1, "sequence": "GGGCUU", "expected_residue_indices": [1, 2, 3, 4, 5, 6]},
    ]
    neg_tests["N13_same_entity_inconsistent_copy_seq"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(feat_ord, expected_incons, rev_ord))

    # N14 (§208.3): pseudo-atom / unknown slot rejected!
    r_n14 = copy.deepcopy(rev_ord); r_n14[len(rev_ord) - 1]["atom_slot_role"] = "PSEUDO_ATOM"
    neg_tests["N14_pseudo_atom_slot_isolated"] = _expect_err(lambda: extract_and_validate_protenix_rna_c1prime_map(feat_ord, expected_rna_instances, r_n14))

    # N15 (§208.3 Codex #1 exact crossing counterexample!): (0,3) and (1,4) crossing pairs rejected!
    neg_tests["N15_crossing_pairs_0_3_and_1_4_rejected"] = _expect_err(
        lambda: build_per_copy_c1prime_restraint_plan(c1_map, {2: [(0, 3, 0.9), (1, 4, 0.8)]}, atom_to_asym, expected_copy_counts)
    )

    # N16 (§208.3): unknown entity in pair plan rejected!
    neg_tests["N16_unknown_entity_in_pair_plan"] = _expect_err(
        lambda: build_per_copy_c1prime_restraint_plan(c1_map, {2: [(0, 4, 0.9)], 99: [(0, 4, 0.8)]}, atom_to_asym, expected_copy_counts)
    )

    # N17 (§208.3): missing copy vs expected copy count rejected!
    neg_tests["N17_missing_copy_vs_expected_copy_count"] = _expect_err(
        lambda: build_per_copy_c1prime_restraint_plan({(2, 2, 0): c1_map[(2, 2, 0)]}, entity_pairs, atom_to_asym, expected_copy_counts)
    )

    assert all(v != "UNEXPECTED_PASS" for v in neg_tests.values())

    # 5. Full 200-Step Real ptx_gen.sample_diffusion Entry/Exit Parity & Dual FP64/FP32 Metrics (§208.4!)
    n_tok = int(feat_ord["token_index"].shape[0])
    cond_gen = torch.Generator(device="cpu").manual_seed(77777)
    base_inputs = {
        "input_feature_dict": {k: v.clone() for k, v in feat_ord.items()},
        "s_inputs": torch.randn((n_tok, 8), generator=cond_gen, dtype=torch.float32),
        "s_trunk": torch.randn((n_tok, 8), generator=cond_gen, dtype=torch.float32),
        "z_trunk": torch.randn((n_tok, n_tok, 4), generator=cond_gen, dtype=torch.float32),
        "pair_z": torch.randn((n_tok, n_tok, 4), generator=cond_gen, dtype=torch.float32),
        "p_lm": torch.randn((n_tok, 4), generator=cond_gen, dtype=torch.float32),
        "c_l": torch.randn((n_tok, 4), generator=cond_gen, dtype=torch.float32),
        "noise_schedule": ptx_gen.InferenceNoiseScheduler(
            s_max=160.0, s_min=4e-4, rho=7, sigma_data=16.0
        )(N_step=200, device=torch.device("cpu"), dtype=torch.float32),
    }

    def run_arm(mode: str, mu: float) -> Dict[str, Any]:
        feat = {k: v.clone() for k, v in base_inputs["input_feature_dict"].items()}
        s_in = base_inputs["s_inputs"].clone()
        s_tr = base_inputs["s_trunk"].clone()
        z_tr = base_inputs["z_trunk"].clone()
        p_z = base_inputs["pair_z"].clone()
        p_lm = base_inputs["p_lm"].clone()
        c_l = base_inputs["c_l"].clone()
        n_sch = base_inputs["noise_schedule"].clone()

        entry_snap = {
            "input_feature_dict": _snapshot_feature_dict(feat),
            "s_inputs": _tensor_fingerprint(s_in),
            "s_trunk": _tensor_fingerprint(s_tr),
            "z_trunk": _tensor_fingerprint(z_tr),
            "pair_z": _tensor_fingerprint(p_z),
            "p_lm": _tensor_fingerprint(p_lm),
            "c_l": _tensor_fingerprint(c_l),
            "noise_schedule": _tensor_fingerprint(n_sch),
        }

        torch.manual_seed(20260505)
        np.random.seed(20260505)
        rng_before = _rng_state_digest()

        dummy = DummyLinearDenoiseNet(target_ord)
        wrapper: Optional[Card5Rna2DDirectX0DenoiseWrapper] = None
        denoise_fn: Any = dummy if mode == "OFF" else Card5Rna2DDirectX0DenoiseWrapper(dummy, plan, mu=mu)
        if mode != "OFF":
            wrapper = denoise_fn

        with torch.no_grad():
            coords = ptx_gen.sample_diffusion(
                denoise_net=denoise_fn,
                input_feature_dict=feat,
                s_inputs=s_in,
                s_trunk=s_tr,
                z_trunk=z_tr,
                pair_z=p_z,
                p_lm=p_lm,
                c_l=c_l,
                noise_schedule=n_sch,
                N_sample=5,
                gamma0=0.8,
                gamma_min=1.0,
                noise_scale_lambda=1.003,
                step_scale_eta=1.5,
                diffusion_chunk_size=2,
                inplace_safe=False,
                guidance_configs=None,
            )

        rng_after = _rng_state_digest()
        exit_snap = {
            "input_feature_dict": _snapshot_feature_dict(feat),
            "s_inputs": _tensor_fingerprint(s_in),
            "s_trunk": _tensor_fingerprint(s_tr),
            "z_trunk": _tensor_fingerprint(z_tr),
            "pair_z": _tensor_fingerprint(p_z),
            "p_lm": _tensor_fingerprint(p_lm),
            "c_l": _tensor_fingerprint(c_l),
            "noise_schedule": _tensor_fingerprint(n_sch),
        }
        if exit_snap != entry_snap:
            raise AdapterSafeError(f"ERR_IMMUTABLE_INPUT_MUTATED_{mode}")

        return {
            "coords": coords,
            "coords_fp": _tensor_fingerprint(coords),
            "entry_snap": entry_snap,
            "rng_before": rng_before,
            "rng_after": rng_after,
            "dummy_trace": dummy.call_trace,
            "wrapper": wrapper,
        }

    arm_off = run_arm("OFF", 0.0)
    arm_mu0 = run_arm("MU0", 0.0)
    arm_pos = run_arm("MU_POS", 1.5)

    # Strict stepwise assertions (§208.4!)
    assert len(arm_off["dummy_trace"]) == 600 and len(arm_mu0["dummy_trace"]) == 600 and len(arm_pos["dummy_trace"]) == 600
    assert arm_off["dummy_trace"] == arm_mu0["dummy_trace"]
    assert arm_mu0["wrapper"] is not None
    assert [r["x0_out_sha256"] for r in arm_mu0["wrapper"].step_records] == [r["x0_raw_sha256"] for r in arm_off["dummy_trace"]]
    assert torch.equal(arm_off["coords"], arm_mu0["coords"])
    assert arm_off["rng_after"] == arm_mu0["rng_after"] == arm_pos["rng_after"]

    w_pos = arm_pos["wrapper"]
    assert w_pos is not None and w_pos.non_constrained_max_disp == 0.0

    # Aggregate pre-writeback FP64 proposed vs post-writeback FP32 realized & per-sample energy!
    chunk_sample_offsets = [0, 2, 4]
    active_by_chunk: List[List[int]] = [[], [], []]
    pre_window_exact = 0
    tail_window_zero = 0

    f64_max_d = 0.0; f64_ngt = 0; f64_nf = 0.0; f64_ot = 0.0; f64_ct = 0.0; f64_cum = 0.0
    f32_max_d = 0.0; f32_ngt = 0; f32_nf = 0.0; f32_ot = 0.0; f32_ct = 0.0; f32_cum = 0.0
    max_coord_scale = 0.0
    total_capped = 0; total_events = 0; total_active_ss = 0

    per_sample_e_before: List[List[float]] = [[] for _ in range(5)]
    per_sample_e_after: List[List[float]] = [[] for _ in range(5)]
    n_ss_e_dec = 0
    n_ss_e_noninc = 0

    for idx, rec in enumerate(w_pos.step_records):
        ch = idx // 200
        st = idx % 200
        if st < 90:
            assert (not rec["active"]) and rec["fp64_max_disp"] == 0.0 and rec["fp32_max_disp"] == 0.0
            assert rec["x0_out_sha256"] == arm_off["dummy_trace"][idx]["x0_raw_sha256"]
            pre_window_exact += 1
        elif st >= 160:
            assert (not rec["active"]) and rec["fp64_max_disp"] == 0.0 and rec["fp32_max_disp"] == 0.0
            tail_window_zero += 1
        else:
            assert rec["active"]
            active_by_chunk[ch].append(st)
            ns = int(rec["chunk_n_sample"])
            total_active_ss += ns
            f64_max_d = max(f64_max_d, rec["fp64_max_disp"])
            f64_ngt += rec["fp64_n_gt_cap"]
            f64_nf = max(f64_nf, rec["fp64_net_force"])
            f64_ot = max(f64_ot, rec["fp64_origin_torque"])
            f64_ct = max(f64_ct, rec["fp64_centered_torque"])
            f64_cum += rec["fp64_cum_disp"]

            f32_max_d = max(f32_max_d, rec["fp32_max_disp"])
            f32_ngt += rec["fp32_n_gt_cap"]
            f32_nf = max(f32_nf, rec["fp32_net_force"])
            f32_ot = max(f32_ot, rec["fp32_origin_torque"])
            f32_ct = max(f32_ct, rec["fp32_centered_torque"])
            f32_cum += rec["fp32_cum_disp"]

            max_coord_scale = max(max_coord_scale, rec["coord_scale_max_abs"])
            total_capped += rec["n_capped_atom_events"]
            total_events += rec["n_constrained_atom_events"]

            s_off = chunk_sample_offsets[ch]
            for local_s, (eb, ea) in enumerate(zip(rec["energy_before_per_sample"], rec["energy_after_per_sample"])):
                per_sample_e_before[s_off + local_s].append(eb)
                per_sample_e_after[s_off + local_s].append(ea)
                if ea < eb:
                    n_ss_e_dec += 1
                if ea <= eb:
                    n_ss_e_noninc += 1

    for ch_steps in active_by_chunk:
        assert ch_steps == list(range(90, 160))
    assert pre_window_exact == 270 and tail_window_zero == 120 and total_active_ss == 350
    assert f64_max_d <= LOCKED_ATOM_CAP_A + 1e-14
    assert f64_nf < 1e-12 and f64_ot < 1e-12 and f64_ct < 1e-12
    pos_vs_off_max_diff = float((arm_pos["coords"] - arm_off["coords"]).abs().max().item())
    assert pos_vs_off_max_diff > 0.0

    per_sample_energy_summary = {
        f"sample_{s}": {
            "n_active_steps": len(per_sample_e_before[s]),
            "mean_energy_before": round(sum(per_sample_e_before[s]) / len(per_sample_e_before[s]), 6),
            "mean_energy_after": round(sum(per_sample_e_after[s]) / len(per_sample_e_after[s]), 6),
            "n_steps_decreased": sum(1 for eb, ea in zip(per_sample_e_before[s], per_sample_e_after[s]) if ea < eb),
        }
        for s in range(5)
    }

    return {
        "schema": "phase5_card5_gate2_protenix_adapter_preaudit_v2",
        "supersedes_v1_discrepancy_record": {
            "v1_script_sha256": "df061d5f8c41fa9bed2947d4734b2d7d420d9ab2e9c67d1e5700238714b444e4",
            "v1_report_sha256": "aac1586fbb9fb2ebf08e875557214f5d154c6a245ad6e8e58c94f72e92fb9056",
            "v1_bug_fixed": "v1 omitted a factor of delta=4 in Cauchy energy & uncapped gradient and omitted eps=1e-8; v2 restores exact 06b6712a L95-98 & d7b1ea5b L493-499 formula.",
        },
        "runtime": {
            "uid": os.getuid(),
            "gid": os.getgid(),
            "python": sys.version.split()[0],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "network_hard_blocked_post_stdlib": net_blocked,
            "os_preimport_seccomp_note": "Script patches socket/urllib post-stdlib; pre-import OS seccomp supplied by outer execution wrapper.",
        },
        "source_provenance": prov,
        "native_schedule_audit": sched_audit,
        "frozen_math_parity_vs_d7b1ea5b": {
            "gate0_synth_v3_sha256": PINNED_GATE0_SYNTH_V3_SHA256,
            "single_pair_cases": parity_cases,
            "central_finite_diff_max_abs_err": fd_checks,
            "batched_5sample_max_diff_vs_d7b1ea5b": max_bat_diff,
            "coincident_atom_error": coinc_err,
            "early_return_param_and_triplet_neg_tests": param_early_neg,
            "list_to_tensor_interface": "Python plan lists converted via convert_plan_lists_to_validated_tensors -> validated (torch.long, torch.long, torch.float64) on x0.device before step validation.",
        },
        "adapter_c1prime_audit": {
            "reverse_table_independently_derived_from_manifest": True,
            "ref_mask_separated_from_atom_slot_role": True,
            "ordered_c1prime_map": {f"e{k[0]}_a{k[1]}_s{k[2]}": v for k, v in sorted(c1_map.items())},
            "out_of_order_storage_coords_exact_match": True,
            "restraint_plan_summary": {
                "n_copies": len(plan["copy_plans"]),
                "n_pairs_total": len(plan["pair_i"]),
                "pair_i": plan["pair_i"],
                "pair_j": plan["pair_j"],
                "weights": plan["weights"],
                "all_pairs_strictly_intrachain_and_noncrossing": True,
            },
            "negative_tests": neg_tests,
        },
        "sample_diffusion_200step_audit": {
            "n_sample": 5,
            "diffusion_chunk_size": 2,
            "chunk_sizes_executed": [2, 2, 1],
            "total_denoise_calls_per_arm": 600,
            "immutable_fields_verified_zero_mutation": [
                "input_feature_dict.*", "s_inputs", "s_trunk", "z_trunk",
                "pair_z", "p_lm", "c_l", "noise_schedule", "x_noisy", "t_hat_noise_level",
            ],
            "expected_changing_fields": [
                "x0_guided (ONLY constrained C1' atoms on active steps 90..159 when mu > 0)",
                "sample_diffusion returned coords [5, N_atom, 3] float32",
            ],
            "off_vs_mu0_600step_exact_bitwise_match": True,
            "off_vs_mu0_final_coords_exact_equal": True,
            "off_coords_sha256": arm_off["coords_fp"]["bytes_sha256"],
            "mu0_coords_sha256": arm_mu0["coords_fp"]["bytes_sha256"],
            "mu_pos_coords_sha256": arm_pos["coords_fp"]["bytes_sha256"],
            "mu_pos_vs_off_max_abs_diff": round(pos_vs_off_max_diff, 6),
            "rng_parity_all_3_arms_exact": True,
            "rng_after_digest": arm_off["rng_after"],
            "mu_pos_active_metrics": {
                "pre_window_0_89_exact_bitwise_match_chunk_steps": pre_window_exact,
                "tail_window_160_199_zero_disp_chunk_steps": tail_window_zero,
                "active_steps_per_chunk": [90, 159],
                "total_active_sample_steps": total_active_ss,
                "non_constrained_atoms_max_disp": w_pos.non_constrained_max_disp,
                "capped_atom_events_numerator": total_capped,
                "constrained_atom_events_denominator": total_events,
                "coord_scale_max_abs_A": round(max_coord_scale, 6),
                "fp64_proposed_pre_writeback": {
                    "max_atom_disp_A": round(f64_max_d, 16),
                    "n_atom_events_strictly_gt_cap_f64_ulp": f64_ngt,
                    "max_excess_above_cap_A": max(0.0, f64_max_d - LOCKED_ATOM_CAP_A),
                    "max_net_force_norm_A": f64_nf,
                    "max_origin_torque_norm_A2": f64_ot,
                    "max_centered_torque_norm_A2": f64_ct,
                    "cumulative_atom_disp_A": round(f64_cum, 7),
                },
                "fp32_realized_post_writeback": {
                    "max_atom_disp_A": round(f32_max_d, 10),
                    "n_atom_events_strictly_gt_cap": f32_ngt,
                    "max_net_force_norm_A": round(f32_nf, 10),
                    "max_origin_torque_norm_A2": round(f32_ot, 7),
                    "max_centered_torque_norm_A2": round(f32_ct, 7),
                    "cumulative_atom_disp_A": round(f32_cum, 7),
                    "rounding_note": "Realized FP32 cast-back exhibits finite FP32 ULP quantization (not exact algebraic conservation; reported separately from theoretical FP64 proposed update).",
                },
                "per_sample_energy_accounting": {
                    "n_active_sample_steps_energy_strictly_decreased": n_ss_e_dec,
                    "n_active_sample_steps_energy_nonincreasing": n_ss_e_noninc,
                    "total_active_sample_steps_denominator": total_active_ss,
                    "per_sample": per_sample_energy_summary,
                },
            },
        },
        "real_vs_stub_boundary": {
            "real_frozen_protenix_executed": [
                "protenix.model.generator.InferenceNoiseScheduler (822be0a1)",
                "protenix.model.generator.sample_diffusion (822be0a1)",
                "protenix.model.utils.centre_random_augmentation / uniform_random_rotation / rot_vec_mul (81784461)",
                "protenix.data.constants.RNA_STD_RESIDUES / PRO_STD_RESIDUES (10a526bd)",
                "protenix.version.__version__ == 2.0.0",
            ],
            "statically_hash_verified_not_imported": [
                "protenix/data/core/featurizer.py (21b8829a) - avoids ccd.py/configs_data DB-path import side effects",
                "protenix/model/protenix.py (2ab922aa) - sample_diffusion call contract verified statically",
            ],
            "stubbed_or_synthetic_not_verified_here": [
                "DummyLinearDenoiseNet replaces Protenix.diffusion_module (zero model weights loaded)",
                "Synthetic 18-token/42-atom input_feature_dict & dummy trunk tensors replace real Featurizer/Pairformer/MSA",
                "CPU FP32 only; H800 GPU kernels, real protenix-v2.pt weights, nhmmer/Rfam/ViennaRNA, and real targets NOT covered",
            ],
            "not_a_gate2_data_tool_or_device_signoff": True,
        },
        "ALL_PREAUDIT_V2_TESTS_PASS": True,
    }


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise AdapterSafeError("ERR_INVALID_CLI_ARGS")


def main() -> None:
    parser = _SafeArgumentParser(add_help=False)
    parser.add_argument("--preaudit_cpu_self_test", action="store_true")
    parser.add_argument("--out_json", type=str, required=True)
    try:
        args = parser.parse_args()
        if not args.preaudit_cpu_self_test:
            raise AdapterSafeError("ERR_SPECIFY_PREAUDIT_CPU_SELF_TEST")
        report = run_gate2_adapter_preaudit_v2()
        sha = write_json_atomic_verified(Path(args.out_json), report)
        print(f"CARD5_GATE2_ADAPTER_PREAUDIT_V2_OK sha256={sha}")
    except AdapterSafeError as e:
        print(f"CARD5_GATE2_ADAPTER_PREAUDIT_V2_ERROR code={e.code}", file=sys.stderr)
        sys.exit(2)
    except Exception:
        print("CARD5_GATE2_ADAPTER_PREAUDIT_V2_ERROR code=ERR_UNEXPECTED_TOPLEVEL", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
