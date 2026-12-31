#!/usr/bin/env python3
"""
Phase 5 Card #3 Stage-1B — Read-Only Blind Intrinsic Geometry Audit & Independent
Boltz-2 8013-Atom Coordinate Re-Verification.

Governing Pre-Lock:
  PHASE5_CARD3_STAGE1B_BLIND_INTRINSIC_GEOM_PRELOCK_v2.md
  SHA-256: be7d5c15c2f606ce0c1a0d0f092c87d0d4d859dd3e9b35edfabbe17c5600456e

Strict Guarantees:
  1. Pure CPU, strictly offline (socket + urllib blocked), UID 65534 (nobody),
     `-O` rejected prior to directory creation, existing output dir rejected untouched.
  2. Strictly READ-ONLY on all Stage-1 files (`229e7223`, `3339f7db`, `eba29164`,
     `d5a4abda`) and upstream `boltz`/`Protenix`. ZERO coordinate modification,
     ZERO `LocalRel v2`, ZERO GPU, ZERO model weight loading, ZERO reference/sealed access.
  3. Non-retroactive: preserves Stage-1 `STOP_AT_BLIND_DIAGNOSTIC` permanently;
     zero functional gating; 4 hard technical gates (`G_TOPO`, `G_REVERIFY_S1`,
     `G_AUDIT_COMPLETENESS`, `G_READONLY_INTEGRITY`).
  4. Separated CCD conformer checks (`ref_pos` vs all 10 conformers per residue,
     fixed canonical `get_conformer` standards for `d0/theta0/chiral_ref`).
  5. Separated Legacy FP32 Stage-1 replay (`1e-5` / `1e-12` / exact 0 int diff)
     vs independent FP64 6-family intrinsic geometry + FP32/FP64 boundary audit.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import math
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# 0. Pre-Import Isolation (`NUMBA_CACHE_DIR` & Hard Offline Network Block)
# ---------------------------------------------------------------------------

_ISOLATED_NUMBA_DIR = Path(
    os.environ.get(
        "NUMBA_CACHE_DIR",
        f"/tmp/boltz2_stage1b_numba_uid{os.getuid()}_{os.getpid()}",
    )
)
_OWNED_NUMBA_DIR = "NUMBA_CACHE_DIR" not in os.environ
_ISOLATED_NUMBA_DIR.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(_ISOLATED_NUMBA_DIR)
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _cleanup_isolated_numba_dir() -> None:
    if _OWNED_NUMBA_DIR and _ISOLATED_NUMBA_DIR.exists():
        shutil.rmtree(str(_ISOLATED_NUMBA_DIR), ignore_errors=True)


atexit.register(_cleanup_isolated_numba_dir)


class _BlockedSocket(socket.socket):
    """Hard runtime offline guard: blocks all outbound socket creation/connection."""

    def connect(self, *args, **kwargs):
        raise RuntimeError("NETWORK_BLOCKED: outbound socket.connect is forbidden in Stage-1B!")

    def connect_ex(self, *args, **kwargs):
        raise RuntimeError("NETWORK_BLOCKED: outbound socket.connect_ex is forbidden in Stage-1B!")


def _blocked_create_connection(*args, **kwargs):
    raise RuntimeError("NETWORK_BLOCKED: socket.create_connection is forbidden in Stage-1B!")


def _blocked_urlopen(*args, **kwargs):
    raise RuntimeError("NETWORK_BLOCKED: urllib.request.urlopen is forbidden in Stage-1B!")


socket.socket = _BlockedSocket  # type: ignore[misc]
socket.create_connection = _blocked_create_connection  # type: ignore[assignment]
urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]

import numpy as np
import torch
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree

from boltz.data import const as boltz_const
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.data.mol import load_canonicals, load_molecules
from boltz.data.module.inferencev2 import collate as boltz_collate
from boltz.data.parse.a3m import parse_a3m
from boltz.data.parse.schema import get_conformer, parse_boltz_schema
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import Input, MSA

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
C3D = ROOT / "RFM_rnp_exec" / "phase5_card3_native_constraint"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
BOLTZ_MOLS_DIR = ROOT / "gx" / "data" / "boltz-cache" / "mols"
PRELOCK_S1B_V2_PATH = C3D / "PHASE5_CARD3_STAGE1B_BLIND_INTRINSIC_GEOM_PRELOCK_v2.md"

for _p in (str(C2A), str(C2B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly read-only imports (NEVER import or invoke `blind_local_clash_relief_v2`)
from local_em_ops import same_type_nonlocal_pair_set
from sparse_dist_ops import CopySymmetricDistancePotential, CopySymmetricRestraint

# ---------------------------------------------------------------------------
# 1. Frozen Protocol Constants & Anchors (Decoupled from Synthetic Fixtures!)
# ---------------------------------------------------------------------------

EXPECTED_PRELOCK_S1B_V2_SHA256 = "be7d5c15c2f606ce0c1a0d0f092c87d0d4d859dd3e9b35edfabbe17c5600456e"

EXPECTED_REAL_ANCHORS: Dict[str, Any] = {
    "prelock_s1b_v2_sha256": EXPECTED_PRELOCK_S1B_V2_SHA256,
    "stage1_manifest_sha256": "229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275",
    "stage1_lock_sha256": "3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8",
    "stage1_raw_coords_sha256": "eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef",
    "stage1_r2_coords_sha256": "d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962",
    "blind_inputs_manifest_v2_sha256": "1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac",
    "phase5_blind_manifest_sha256": "4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69",
    "blind_packets_sha256": "260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4",
    "msa_9n9c_a3m_sha256": "fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "prot_seq_sha256": "6fdc57cef749870bf580e7db68104be4c2d3a44a5a7000c00905ca936d419753",
    "rna_seq_sha256": "7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5",
    "atom_names_sha256": "4931d92555c4d95c5608655c176c41fe0b9abbeb8e85b898fbd9bcc1c5a8ba4d",
    "shared_feats_base_digest": "c4bf7f3d36ce91266fdb1128cbd0505e5a4ccab318b747dbaf82fff266587445",
    "prot_len_9n9c": 365,
    "rna_len_9n9c": 93,
    "n_valid_tokens_9n9c": 823,
    "n_valid_atoms_9n9c": 8013,
    "a_pad_9n9c": 8032,
}

FEAT_NP_SEED = 20261229
FEAT_TORCH_SEED = 2026122901
A3M_PARSE_MAX_SEQS = 8192
FEATURIZER_MAX_SEQS = int(boltz_const.max_msa_seqs)
D_UPPER_A = 18.0
HUBER_DELTA_A = 4.0
DENOM_K = 5.0
CLOSE_CONTACT_CUTOFF_A = 1.5
EXPECTED_MULTIPLICITY = 5
SELECTED_9N9C_PIDS = ("pkt_01", "pkt_03", "pkt_04", "pkt_06")
ALL_ROLES = ("U", "B", "C_A", "C_B", "W_A", "W_B")
R2_REPEAT_ARM_KEY = "pkt_01__C_A"
R2_REPEAT_DICT_KEY = "pkt_01__C_A__R2_REPEAT"
EXPECTED_DUPLICATE_ARM_PAIRS = (("pkt_01__C_A", "pkt_06__W_A"), ("pkt_01__C_B", "pkt_06__W_B"))
EXPECTED_STAGE1_RUNNER_V2_SHA256 = "2bc4a130ecfd68f72c225eec6ae78a4bdb9661bc9ddd1198b8ba78a493bef2a4"
CANONICAL_24_RESIDUES: Tuple[str, ...] = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "A", "C", "G", "U",
)
EXPECTED_CCD_CONFS_PER_RES = 10

# Standard inter-residue polymer ideal lengths & angles (Pre-Lock v2 Section 4, Family 1)
IDEAL_PEPTIDE_CN_A = 1.329
IDEAL_RNA_O3P_A = 1.607
INTER_PROT_ANGLES_DEG: Dict[str, float] = {
    "CA-C-N": 116.2,
    "O-C-N": 123.0,
    "C-N-CA_nonPRO": 121.7,
    "C-N-CA_PRO": 122.0,
    "C-N-CD_PRO": 121.0,
}
INTER_RNA_ANGLES_DEG: Dict[str, float] = {
    "C3'-O3'-P": 119.7,
    "O3'-P-O5'": 104.0,
    "O3'-P-OP1": 108.2,
    "O3'-P-OP2": 108.2,
}

# Frozen cyclic polygon vertex orders for all 9 canonical ring types (Family 4)
RING_POLYGON_SPECS: Dict[str, Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = {
    # key -> (polymer_kind, allowed_res_names, cyclic_perimeter_atom_names)
    "rna_ribose_5": ("RNA", ("A", "C", "G", "U"), ("C1'", "C2'", "C3'", "C4'", "O4'")),
    "rna_pyr_6": ("RNA", ("C", "U"), ("N1", "C2", "N3", "C4", "C5", "C6")),
    "rna_pur_6": ("RNA", ("A", "G"), ("N1", "C2", "N3", "C4", "C5", "C6")),
    "rna_pur_5": ("RNA", ("A", "G"), ("N9", "C8", "N7", "C5", "C4")),
    "prot_phe_tyr_6": ("PROTEIN", ("PHE", "TYR"), ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")),
    "prot_his_5": ("PROTEIN", ("HIS",), ("CG", "ND1", "CE1", "NE2", "CD2")),
    "prot_trp_5": ("PROTEIN", ("TRP",), ("CG", "CD1", "NE1", "CE2", "CD2")),
    "prot_trp_6": ("PROTEIN", ("TRP",), ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3")),
    "prot_pro_5": ("PROTEIN", ("PRO",), ("N", "CA", "CB", "CG", "CD")),
}

# Planarity atom sets (Family 3: strictly separate core vs full nucleobase!)
PLANAR_CORE_SPECS: Dict[str, Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = {
    "rna_base_core_pyr": ("RNA", ("C", "U"), ("N1", "C2", "N3", "C4", "C5", "C6")),
    "rna_base_core_pur": ("RNA", ("A", "G"), ("N9", "C8", "N7", "C5", "C4", "N1", "C2", "N3", "C6")),
    "prot_arom_core_phe_tyr": ("PROTEIN", ("PHE", "TYR"), ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")),
    "prot_arom_core_his": ("PROTEIN", ("HIS",), ("CG", "ND1", "CE1", "NE2", "CD2")),
    "prot_arom_core_trp": ("PROTEIN", ("TRP",), ("CG", "CD1", "NE1", "CE2", "CD2", "CE3", "CZ3", "CH2", "CZ2")),
}
RNA_EXOCYCLIC_ATOMS: Dict[str, Tuple[str, ...]] = {
    "A": ("N6",),
    "G": ("O6", "N2"),
    "C": ("O2", "N4"),
    "U": ("O2", "O4"),
}

# Explicit periodic coarse Ramachandran allowed boxes in (-180, 180] (`custom_coarse_rama_proxy`)
# NOTE: Explicitly labeled as a custom coarse proxy, NOT MolProbity KDE!
CUSTOM_COARSE_RAMA_BOXES: Dict[str, List[Tuple[float, float, float, float]]] = {
    # Each box: (phi_min, phi_max, psi_min, psi_max) in degrees on (-180, 180]
    "general": [
        (-180.0, -30.0, -80.0, 180.0),   # alpha-R + beta + PPII broad allowed region
        (-180.0, -30.0, -180.0, -120.0), # wrapped beta upper-left extension
        (25.0, 110.0, -30.0, 90.0),      # left-handed alpha-L region
    ],
    "PRO": [
        (-105.0, -35.0, -70.0, 180.0),   # PRO constrained phi in alpha-R / PPII / beta
        (-105.0, -35.0, -180.0, -140.0), # wrapped upper PPII
    ],
    "GLY": [
        (-180.0, -30.0, -180.0, 180.0),  # symmetric broad left half
        (30.0, 180.0, -180.0, 180.0),    # symmetric broad right half
        (-30.0, 30.0, -180.0, -140.0),   # extended top/bottom bridge
        (-30.0, 30.0, 140.0, 180.0),
    ],
}

RNA_SLIDING_WINDOWS = (5, 9, 15, 25, 45)
PROT_SLIDING_WINDOWS = (7, 15, 31, 61, 121)
SCALE_RATIO_MIN_DENOM_A = 1e-6
OUTLIER_DETAIL_CAP = 50


# ---------------------------------------------------------------------------
# 2. Core Guards, Deterministic Serialization, SHA, & Atomic 0444 Publisher
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__ or int(getattr(sys.flags, "optimize", 0)) > 0:
        raise RuntimeError("Python -O / -OO optimization mode is forbidden in Stage-1B!")


def _require_nobody_uid() -> None:
    if os.getuid() != 65534:
        raise RuntimeError(f"Stage-1B must run as nobody (UID 65534), got UID={os.getuid()}!")


def _verify_network_blocked() -> None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.connect(("127.0.0.1", 1))
        finally:
            try:
                s.close()
            except OSError:
                pass
    except (RuntimeError, PermissionError, OSError) as exc:
        # Both Python-level NETWORK_BLOCKED and OS/seccomp EPERM/EACCES confirm outbound network is blocked!
        if isinstance(exc, RuntimeError) and "NETWORK_BLOCKED" not in str(exc):
            raise
    else:
        raise RuntimeError("Network block verification failed!")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    """Exact Stage-1 v2 tensor digest: `<dtype>|<shape>|<little-endian C-order bytes>`."""
    arr = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(b"|")
    h.update(",".join(str(s) for s in arr.shape).encode("ascii"))
    h.update(b"|")
    h.update(arr.numpy().tobytes())
    return h.hexdigest()


def shared_shas_digest(shared_shas: Mapping[str, str]) -> str:
    return sha256_bytes(strict_json_dumps(dict(sorted(shared_shas.items()))).encode("utf-8"))


def _sanitize_json_obj(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during strict JSON serialization: {obj}")
        return obj
    if isinstance(obj, np.generic):
        return _sanitize_json_obj(obj.item())
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_obj(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported type for strict JSON serialization: {type(obj)}")


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(
        _sanitize_json_obj(obj),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def _json_values_match(a: Any, b: Any, *, tol: float = 1e-12, path: str = "") -> Tuple[bool, str]:
    if type(a) is bool or type(b) is bool:
        if type(a) is not type(b) or a != b:
            return False, f"{path}: bool mismatch {a!r} vs {b!r}"
        return True, ""
    if a is None or b is None:
        if a is not b:
            return False, f"{path}: None mismatch {a!r} vs {b!r}"
        return True, ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            return False, f"{path}: non-finite {a!r} vs {b!r}"
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                return False, f"{path}: int mismatch {a} vs {b}"
            return True, ""
        if abs(float(a) - float(b)) > tol:
            return False, f"{path}: float diff {abs(float(a) - float(b))} > {tol} ({a} vs {b})"
        return True, ""
    if isinstance(a, str) and isinstance(b, str):
        if a != b:
            return False, f"{path}: str mismatch {a!r} vs {b!r}"
        return True, ""
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, f"{path}: list len {len(a)} vs {len(b)}"
        for i, (xa, xb) in enumerate(zip(a, b)):
            ok, msg = _json_values_match(xa, xb, tol=tol, path=f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, ""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False, f"{path}: dict keys {sorted(a.keys())} vs {sorted(b.keys())}"
        for k in sorted(a.keys()):
            ok, msg = _json_values_match(a[k], b[k], tol=tol, path=f"{path}.{k}" if path else str(k))
            if not ok:
                return False, msg
        return True, ""
    return False, f"{path}: type mismatch {type(a).__name__} vs {type(b).__name__}"


def write_exclusive_file_bytes(path: Path, payload: bytes) -> None:
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        try:
            os.unlink(str(path))
        except OSError:
            pass
        raise


@contextmanager
def _IsolatedCpuRng(seed: int):
    """Save/restore ONLY `torch.default_generator` (CPU) — matches Stage-1 v2."""
    prev = torch.default_generator.get_state()
    torch.default_generator.manual_seed(int(seed))
    try:
        yield
    finally:
        torch.default_generator.set_state(prev)


class ExclusiveRunPublisher:
    """Exclusive atomic 0444 publisher: post-write verifier runs BEFORE `_committed=True`.

    Pre-claim check: rejects existing `out_dir` untouched with `FileExistsError` (ZERO writes!).
    Post-claim failure (including verifier failure or mid-init failure): cleans all staged/published
    files and leaves solely `0444 RUN_FAILED.json`.
    """

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.staging_dir = self.out_dir / "_staging"
        self.status_path = self.out_dir / "RUN_STATUS.json"
        self._committed = False
        self._claimed = False
        self._published_files: List[Path] = []

    def __enter__(self) -> "ExclusiveRunPublisher":
        os.mkdir(str(self.out_dir), 0o755)  # Atomic O_EXCL dir claim; raises FileExistsError untouched!
        self._claimed = True
        try:
            os.mkdir(str(self.staging_dir), 0o755)
            self._write_status("RUNNING")
        except Exception as exc:
            self._rollback_to_failed(f"Publisher init failed: {exc}", traceback.format_exc())
            raise
        return self

    def _write_status(self, state: str) -> None:
        tmp = self.out_dir / ".RUN_STATUS.tmp"
        tmp.write_text(strict_json_dumps({"status": state, "pid": os.getpid(), "uid": os.getuid()}), encoding="utf-8")
        os.replace(str(tmp), str(self.status_path))

    def _remove_path_force(self, p: Path) -> None:
        if not p.exists() and not p.is_symlink():
            return
        try:
            if p.is_dir():
                for root_d, dirs, files in os.walk(str(p), topdown=False):
                    for fn in files:
                        fp = Path(root_d) / fn
                        try:
                            os.chmod(str(fp), 0o644)
                        except OSError:
                            pass
                        fp.unlink(missing_ok=True)
                    for dn in dirs:
                        dp = Path(root_d) / dn
                        try:
                            os.chmod(str(dp), 0o755)
                        except OSError:
                            pass
                        dp.rmdir()
                os.chmod(str(p), 0o755)
                p.rmdir()
            else:
                try:
                    os.chmod(str(p), 0o644)
                except OSError:
                    pass
                p.unlink(missing_ok=True)
        except OSError:
            pass

    def _rollback_to_failed(self, reason: str, tb_str: str) -> None:
        if not self._claimed or not self.out_dir.exists():
            return
        for child in list(self.out_dir.iterdir()):
            self._remove_path_force(child)
        fail_payload = strict_json_dumps({
            "status": "FAILED_TECHNICAL_INVALID",
            "reason": str(reason),
            "traceback_tail": tb_str[-1500:],
            "uid": os.getuid(),
        }).encode("utf-8")
        fail_path = self.out_dir / "RUN_FAILED.json"
        write_exclusive_file_bytes(fail_path, fail_payload)
        os.chmod(str(fail_path), 0o444)

    def commit_0444(
        self,
        payload_bytes_by_name: Mapping[str, bytes],
        *,
        verifier_fn: Optional[Callable[[Path], None]] = None,
    ) -> Dict[str, Any]:
        _require(self._claimed and not self._committed, "Invalid publisher state")
        _require("PUBLISH_MANIFEST.json" not in payload_bytes_by_name, "Manifest auto-generated")
        manifest_files: Dict[str, Dict[str, Any]] = {}
        staged_paths: List[Tuple[str, Path]] = []
        for fname in sorted(payload_bytes_by_name.keys()):
            raw = payload_bytes_by_name[fname]
            sp = self.staging_dir / fname
            write_exclusive_file_bytes(sp, raw)
            staged_paths.append((fname, sp))
            manifest_files[fname] = {"mode": "0444", "size_bytes": len(raw), "sha256": sha256_bytes(raw)}

        manifest_obj = {
            "status": "PUBLISHED_0444_VERIFIED",
            "schema": "phase5_card3_stage1b_publish_manifest_v2",
            "files": manifest_files,
        }
        manifest_bytes = strict_json_dumps(manifest_obj).encode("utf-8")
        sp_man = self.staging_dir / "PUBLISH_MANIFEST.json"
        write_exclusive_file_bytes(sp_man, manifest_bytes)
        staged_paths.append(("PUBLISH_MANIFEST.json", sp_man))

        # Move into out_dir & lock 0444 BEFORE removing staging/status
        for fname, sp in staged_paths:
            dst = self.out_dir / fname
            os.replace(str(sp), str(dst))
            os.chmod(str(dst), 0o444)
            self._published_files.append(dst)

        self._remove_path_force(self.staging_dir)
        self._remove_path_force(self.status_path)

        # CRITICAL: `_committed` remains False until `verifier_fn` succeeds!
        if verifier_fn is not None:
            verifier_fn(self.out_dir)

        self._committed = True
        return {
            "manifest_sha256": sha256_bytes(manifest_bytes),
            "files": manifest_files,
        }

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if not self._committed:
            reason = f"{exc_type.__name__}: {exc_val}" if exc_type is not None else "Exited publisher without commit"
            tb_s = "".join(traceback.format_exception(exc_type, exc_val, exc_tb)) if exc_type is not None else ""
            self._rollback_to_failed(reason, tb_s)
        return False


def snapshot_readonly_bundle(bundle_dir: Path, expected_shas: Mapping[str, str]) -> Dict[str, Dict[str, Any]]:
    """Snapshot exact 4-file Stage-1 bundle permissions, sizes, mtimes, and SHAs."""
    _require(bundle_dir.exists() and bundle_dir.is_dir(), f"Missing bundle dir: {bundle_dir}")
    actual_names = sorted(p.name for p in bundle_dir.iterdir())
    exp_names = sorted(expected_shas.keys())
    _require(actual_names == exp_names, f"Stage-1 bundle exact file set mismatch: {actual_names} != {exp_names}")
    snap: Dict[str, Dict[str, Any]] = {}
    for fn in exp_names:
        fp = bundle_dir / fn
        st = fp.stat()
        mode = stat.S_IMODE(st.st_mode)
        _require(mode == 0o444, f"Stage-1 file {fp} mode {oct(mode)} != 0o444")
        sha = sha256_file(fp)
        _require(sha == expected_shas[fn], f"Stage-1 file {fn} SHA mismatch: {sha} != {expected_shas[fn]}")
        snap[fn] = {"mode": oct(mode), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "sha256": sha}
    return snap


def verify_readonly_bundle_unchanged(
    bundle_dir: Path,
    before_snap: Mapping[str, Mapping[str, Any]],
    expected_shas: Mapping[str, str],
) -> None:
    after_snap = snapshot_readonly_bundle(bundle_dir, expected_shas)
    _require(after_snap == dict(before_snap), f"Stage-1 read-only integrity violated! {before_snap} vs {after_snap}")


# ---------------------------------------------------------------------------
# 3. Offline CPU Featurization, Complete Local CCD Loading, & Conformer Separation
# ---------------------------------------------------------------------------

def _signed_vol_np(xyz: np.ndarray, quartets: np.ndarray) -> np.ndarray:
    """FP64 signed tetrahedral volume V = (b-a) . ((c-a) x (d-a)) for [M, 4] indices."""
    if len(quartets) == 0:
        return np.zeros((0,), dtype=np.float64)
    a = xyz[quartets[:, 0]]
    b = xyz[quartets[:, 1]]
    c = xyz[quartets[:, 2]]
    d = xyz[quartets[:, 3]]
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))


def decode_msa_row0_protein_sequence(msa_obj: MSA) -> Tuple[str, int]:
    _require(len(msa_obj.sequences) > 0, "Empty MSA sequences")
    row0 = msa_obj.sequences[0]
    start, end = int(row0["res_start"]), int(row0["res_end"])
    tok_ids = [int(x["res_type"]) for x in msa_obj.residues[start:end]]
    chars: List[str] = []
    for tid in tok_ids:
        _require(0 <= tid < len(boltz_const.tokens), f"Out-of-range MSA token_id={tid}")
        tname = boltz_const.tokens[tid]
        if tname == "-":
            chars.append("-")
        elif tname in boltz_const.prot_token_to_letter:
            chars.append(boltz_const.prot_token_to_letter[tname])
        else:
            raise ValueError(f"Unexpected non-protein token in A3M query row: {tname}")
    n_del = int(row0["del_end"]) - int(row0["del_start"])
    return "".join(chars), n_del


def parse_and_verify_local_protein_a3m(
    a3m_path: Path,
    expected_query_seq: str,
    *,
    expected_sha256: Optional[str] = None,
    max_seqs: int = A3M_PARSE_MAX_SEQS,
) -> Tuple[MSA, Dict[str, Any]]:
    _require(a3m_path.exists() and a3m_path.is_file(), f"Missing A3M: {a3m_path}")
    actual_sha = sha256_file(a3m_path)
    if expected_sha256 is not None:
        _require(actual_sha == expected_sha256, f"A3M SHA mismatch: {actual_sha} != {expected_sha256}")
    msa_obj = parse_a3m(a3m_path, taxonomy=None, max_seqs=int(max_seqs))
    q_seq, n_del = decode_msa_row0_protein_sequence(msa_obj)
    _require(q_seq == expected_query_seq, f"A3M query mismatch: len {len(q_seq)} vs {len(expected_query_seq)}")
    _require(n_del == 0, f"A3M row 0 has non-zero deletions: {n_del}")
    for idx, row in enumerate(msa_obj.sequences):
        rlen = int(row["res_end"]) - int(row["res_start"])
        _require(rlen == len(expected_query_seq), f"A3M row {idx} length {rlen} != {len(expected_query_seq)}")
    return msa_obj, {
        "a3m_path": str(a3m_path),
        "a3m_sha256": actual_sha,
        "a3m_parse_max_seqs": int(max_seqs),
        "query_len": len(q_seq),
        "query_sha256": sha256_bytes(q_seq.encode("ascii")),
        "effective_parsed_depth": int(len(msa_obj.sequences)),
    }


def extract_shared_feats_shas(
    feats: Mapping[str, Any],
    *,
    exclude_keys: Iterable[str] = ("contact_conditioning", "contact_threshold"),
) -> Dict[str, str]:
    excl = set(exclude_keys)
    out: Dict[str, str] = {}
    for k in sorted(feats.keys()):
        if k in excl:
            continue
        v = feats[k]
        if torch.is_tensor(v):
            out[k] = sha256_tensor(v)
    return out


def load_complete_local_ccd_molecules(
    mol_dir: Path,
    needed_res_names: Iterable[str],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Load ALL 24 canonical polymer residues (20 aa + 4 RNA nt A/C/G/U) PLUS any additional
    needed residues strictly from local `mol_dir`, returning `(molecules, ccd_mol_pkl_shas)`.
    """
    mol_dir = Path(mol_dir)
    _require(mol_dir.exists() and mol_dir.is_dir(), f"Missing local mol_dir: {mol_dir}")
    ccd = load_canonicals(str(mol_dir))
    _require(len(ccd) > 0, "load_canonicals returned empty dict")
    molecules: Dict[str, Any] = dict(ccd)
    all_required = sorted(set(CANONICAL_24_RESIDUES) | set(str(r) for r in needed_res_names))
    missing = sorted(set(all_required) - set(molecules.keys()))
    if missing:
        for rn in missing:
            pkl_p = mol_dir / f"{rn}.pkl"
            _require(pkl_p.exists() and pkl_p.is_file(), f"Missing local CCD pkl: {pkl_p}")
        molecules.update(load_molecules(str(mol_dir), missing))
    ccd_pkl_shas: Dict[str, str] = {}
    for rn in all_required:
        pkl_p = mol_dir / f"{rn}.pkl"
        _require(pkl_p.exists() and pkl_p.is_file(), f"Missing local CCD pkl for hash binding: {pkl_p}")
        ccd_pkl_shas[rn] = sha256_file(pkl_p)
    _require(all(rn in ccd_pkl_shas for rn in CANONICAL_24_RESIDUES), "Missing canonical 24 CCD SHA binding!")
    return molecules, ccd_pkl_shas


def _extract_ccd_residue_standards(
    res_name: str,
    raw_mol: Any,
    *,
    bond_dist_cutoff_A: float = 1.95,
    expected_n_confs: Optional[int] = EXPECTED_CCD_CONFS_PER_RES,
) -> Dict[str, Any]:
    """Build fixed canonical CCD bond/angle/chiral standards from `get_conformer(mol)` AND
    verify induced RDKit `GetBonds()` == `<1.95 A` pairwise graph across ALL conformers (asserting
    exact `expected_n_confs=10` for all 24 canonical polymer residues!).
    """
    _require(res_name in boltz_const.ref_atoms, f"Residue {res_name} absent from boltz_const.ref_atoms")
    ref_atom_names = list(boltz_const.ref_atoms[res_name])
    mol = AllChem.RemoveHs(raw_mol, sanitize=False)
    name_to_atom = {a.GetProp("name"): a for a in mol.GetAtoms()}
    ref_atoms = [name_to_atom[nm] for nm in ref_atom_names]
    rdkit_idx_to_local = {a.GetIdx(): loc_i for loc_i, a in enumerate(ref_atoms)}
    elem_z = [int(a.GetAtomicNum()) for a in ref_atoms]

    # Induced RDKit covalent bond graph on `const.ref_atoms[res_name]`
    rdkit_edges: Set[Tuple[int, int]] = set()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in rdkit_idx_to_local and v in rdkit_idx_to_local:
            lu, lv = rdkit_idx_to_local[u], rdkit_idx_to_local[v]
            if lu != lv:
                rdkit_edges.add((min(lu, lv), max(lu, lv)))

    n_confs = int(mol.GetNumConformers())
    if expected_n_confs is not None:
        _require(n_confs == int(expected_n_confs), f"CCD {res_name} has {n_confs} conformers != expected {expected_n_confs}!")
    else:
        _require(n_confs >= 1, f"CCD {res_name} has 0 conformers")
    all_conf_coords: Dict[int, np.ndarray] = {}
    all_conf_dmat: Dict[int, np.ndarray] = {}

    for conf in mol.GetConformers():
        cid = int(conf.GetId())
        xyz = np.zeros((len(ref_atoms), 3), dtype=np.float64)
        for loc_i, a in enumerate(ref_atoms):
            pos = conf.GetAtomPosition(a.GetIdx())
            xyz[loc_i] = (float(pos.x), float(pos.y), float(pos.z))
        dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        dist_edges: Set[Tuple[int, int]] = set()
        m = len(ref_atoms)
        for i in range(m):
            for j in range(i + 1, m):
                if 1e-5 < dmat[i, j] < bond_dist_cutoff_A:
                    dist_edges.add((i, j))
        _require(
            dist_edges == rdkit_edges,
            f"CCD {res_name} conf {cid}: induced RDKit bond graph != <{bond_dist_cutoff_A} A graph! "
            f"rdkit_only={sorted(rdkit_edges - dist_edges)}, dist_only={sorted(dist_edges - rdkit_edges)}",
        )
        all_conf_coords[cid] = xyz
        all_conf_dmat[cid] = dmat

    # Fixed canonical diagnostic reference conformer (`get_conformer(mol)`)
    def_conf = get_conformer(mol)
    def_cid = int(def_conf.GetId())
    def_xyz = all_conf_coords[def_cid]
    def_dmat = all_conf_dmat[def_cid]

    # Fixed ideal bond lengths & 1-3 angles from `def_xyz`
    bonds_sorted = sorted(rdkit_edges)
    bond_d0 = {e: float(def_dmat[e[0], e[1]]) for e in bonds_sorted}
    adj: Dict[int, List[int]] = {i: [] for i in range(len(ref_atoms))}
    for u, v in bonds_sorted:
        adj[u].append(v)
        adj[v].append(u)
    angles_13: Dict[Tuple[int, int, int], float] = {}
    for center, nbrs in adj.items():
        nbrs_s = sorted(nbrs)
        for i_k in range(len(nbrs_s)):
            for j_k in range(i_k + 1, len(nbrs_s)):
                ea, eb = nbrs_s[i_k], nbrs_s[j_k]
                v1 = def_xyz[ea] - def_xyz[center]
                v2 = def_xyz[eb] - def_xyz[center]
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                _require(n1 > 1e-6 and n2 > 1e-6, f"Degenerate CCD angle in {res_name}")
                cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                angles_13[(ea, center, eb)] = float(math.degrees(math.acos(cos_t)))

    return {
        "res_name": res_name,
        "ref_atom_names": ref_atom_names,
        "elem_z": elem_z,
        "n_confs": n_confs,
        "default_conf_id": def_cid,
        "rdkit_edges": bonds_sorted,
        "bond_d0": bond_d0,
        "angles_13": angles_13,
        "all_conf_coords": all_conf_coords,
        "all_conf_dmat": all_conf_dmat,
        "default_coords": def_xyz,
    }


def _residue_chiral_specs_local(
    res_name: str,
    mol_type: int,
    name_to_local: Mapping[str, int],
) -> List[Tuple[str, str, Tuple[int, int, int, int]]]:
    """Return list of `(chiral_kind, center_name, (a, b, c, d))` in local residue atom indices."""
    out: List[Tuple[str, str, Tuple[int, int, int, int]]] = []
    if mol_type == int(boltz_const.chain_type_ids["PROTEIN"]):
        if res_name != "GLY":
            if all(k in name_to_local for k in ("CA", "N", "C", "CB")):
                out.append(("prot_ca", "CA", (name_to_local["CA"], name_to_local["N"], name_to_local["C"], name_to_local["CB"])))
        if res_name == "ILE" and all(k in name_to_local for k in ("CB", "CA", "CG1", "CG2")):
            out.append(("prot_cb", "CB", (name_to_local["CB"], name_to_local["CA"], name_to_local["CG1"], name_to_local["CG2"])))
        if res_name == "THR" and all(k in name_to_local for k in ("CB", "CA", "OG1", "CG2")):
            out.append(("prot_cb", "CB", (name_to_local["CB"], name_to_local["CA"], name_to_local["OG1"], name_to_local["CG2"])))
    elif mol_type == int(boltz_const.chain_type_ids["RNA"]):
        n_base = "N9" if "N9" in name_to_local else "N1"
        for cname, spec in (
            ("C1'", ("C1'", "O4'", "C2'", n_base)),
            ("C2'", ("C2'", "C1'", "C3'", "O2'")),
            ("C3'", ("C3'", "C2'", "C4'", "O3'")),
            ("C4'", ("C4'", "C3'", "C5'", "O4'")),
        ):
            if all(k in name_to_local for k in spec):
                out.append(("rna_sugar", cname, tuple(name_to_local[k] for k in spec)))  # type: ignore[arg-type]
    return out


def build_boltz2_offline_ref_free_topology(
    *,
    name: str,
    prot_seq: str,
    rna_seq: str,
    prot_a3m_path: Path,
    mol_dir: Path,
    expected_a3m_sha256: Optional[str] = None,
    feat_np_seed: int = FEAT_NP_SEED,
    feat_torch_seed: int = FEAT_TORCH_SEED,
    a3m_parse_max_seqs: int = A3M_PARSE_MAX_SEQS,
    featurizer_max_seqs: int = FEATURIZER_MAX_SEQS,
    expected_stage1_atom_names_sha256: Optional[str] = None,
    expected_stage1_shared_shas: Optional[Mapping[str, str]] = None,
    expected_stage1_shared_digest: Optional[str] = None,
) -> Dict[str, Any]:
    """Hermetic offline CPU featurization + separated CCD conformer audit + self-contained sidecar."""
    _verify_network_blocked()
    mol_dir = Path(mol_dir)
    ccd = load_canonicals(str(mol_dir))
    _require(len(ccd) > 0, "load_canonicals returned empty dict")

    msa_obj, msa_audit = parse_and_verify_local_protein_a3m(
        prot_a3m_path,
        prot_seq,
        expected_sha256=expected_a3m_sha256,
        max_seqs=a3m_parse_max_seqs,
    )
    schema = {
        "version": 1,
        "sequences": [
            {"protein": {"id": ["A", "B"], "sequence": prot_seq, "msa": str(prot_a3m_path)}},
            {"rna": {"id": ["C"], "sequence": rna_seq}},
        ],
    }
    target = parse_boltz_schema(name=name, schema=schema, ccd=ccd, mol_dir=mol_dir, boltz_2=True)
    _require(len(target.record.chains) == 3, f"Expected 3 chains, got {len(target.record.chains)}")
    _require(int(target.record.chains[2].msa_id) == -1, "RNA chain must use msa_id=-1")

    input_data = Input(
        structure=target.structure,
        msa={0: msa_obj, 1: msa_obj},
        record=target.record,
        residue_constraints=target.residue_constraints,
        templates=target.templates,
        extra_mols=target.extra_mols,
    )
    tokenized = Boltz2Tokenizer().tokenize(input_data)
    present_res_names = sorted(set(str(x) for x in tokenized.tokens["res_name"].tolist()))
    molecules, ccd_mol_pkl_shas = load_complete_local_ccd_molecules(mol_dir, present_res_names)

    np_rng = np.random.default_rng(int(feat_np_seed))
    featurizer = Boltz2Featurizer()
    with _IsolatedCpuRng(int(feat_torch_seed)):
        raw_features = featurizer.process(
            tokenized,
            molecules=molecules,
            random=np_rng,
            training=False,
            max_atoms=None,
            max_tokens=None,
            max_seqs=int(featurizer_max_seqs),
            pad_to_max_seqs=False,
            single_sequence_prop=0.0,
            msa_sampling=False,
            compute_frames=True,
            inference_pocket_constraints=None,
            inference_contact_constraints=None,
            compute_constraint_features=True,
            override_method=None,
            compute_affinity=False,
        )
    feats = boltz_collate([raw_features])
    shared_shas = extract_shared_feats_shas(feats)
    shared_digest = shared_shas_digest(shared_shas)

    # Verify exact Stage-1 shared_feats hashes if expected
    if expected_stage1_shared_shas is not None:
        _require(
            set(shared_shas.keys()) == set(expected_stage1_shared_shas.keys()),
            f"shared_feats_base_shas key mismatch: {len(shared_shas)} vs {len(expected_stage1_shared_shas)}",
        )
        mismatches = [k for k in sorted(expected_stage1_shared_shas.keys()) if shared_shas[k] != expected_stage1_shared_shas[k]]
        _require(len(mismatches) == 0, f"shared_feats_base_shas mismatch on keys: {mismatches[:10]}")
    if expected_stage1_shared_digest is not None:
        _require(
            shared_digest == expected_stage1_shared_digest,
            f"shared_feats_base_digest mismatch: {shared_digest} != {expected_stage1_shared_digest}",
        )

    # Precompute fixed CCD standards + verify RDKit == <1.95 A across ALL 24 x 10 = 240 canonical conformers!
    all_ccd_names = sorted(set(CANONICAL_24_RESIDUES) | set(present_res_names))
    ccd_standards: Dict[str, Dict[str, Any]] = {}
    n_ccd_confs_audited = 0
    for rn in all_ccd_names:
        exp_nc = EXPECTED_CCD_CONFS_PER_RES if rn in CANONICAL_24_RESIDUES else None
        ccd_standards[rn] = _extract_ccd_residue_standards(rn, molecules[rn], expected_n_confs=exp_nc)
        n_ccd_confs_audited += int(ccd_standards[rn]["n_confs"])
    _require(len([rn for rn in CANONICAL_24_RESIDUES if rn in ccd_standards]) == 24, "Must audit all 24 canonical CCD residues!")
    _require(sum(int(ccd_standards[rn]["n_confs"]) for rn in CANONICAL_24_RESIDUES) == 240, "Must audit all 24x10=240 canonical CCD conformers!")

    # Extract dimensions & validate contiguous valid prefixes
    tok_pad = feats["token_pad_mask"][0].bool()
    T_pad = int(tok_pad.shape[0])
    N_valid_tok = int(tok_pad.sum().item())
    _require(N_valid_tok == 2 * len(prot_seq) + len(rna_seq), "Valid token count mismatch")
    _require(bool(tok_pad[:N_valid_tok].all().item()), "Valid tokens not contiguous prefix")
    if T_pad > N_valid_tok:
        _require(not bool(tok_pad[N_valid_tok:].any().item()), "Trailing padded tokens non-zero")

    atom_pad = feats["atom_pad_mask"][0].bool()
    A_pad = int(atom_pad.shape[0])
    N_valid_atoms = int(atom_pad.sum().item())
    _require(A_pad % 32 == 0 and A_pad >= N_valid_atoms > 0, f"Invalid atom padding: {N_valid_atoms}/{A_pad}")
    _require(bool(atom_pad[:N_valid_atoms].all().item()), "Valid atoms not contiguous prefix")
    if A_pad > N_valid_atoms:
        _require(not bool(atom_pad[N_valid_atoms:].any().item()), "Trailing padded atoms non-zero")

    a2t_valid = feats["atom_to_token"][0, :N_valid_atoms].argmax(dim=-1).cpu().numpy()
    t2rep_valid = feats["token_to_rep_atom"][0, :N_valid_tok].argmax(dim=-1).cpu().numpy()
    t2ctr_valid = feats["token_to_center_atom"][0, :N_valid_tok].argmax(dim=-1).cpu().numpy()
    f_idx_np = feats["frames_idx"][0, 0, :N_valid_tok].cpu().numpy()
    asym_tok = feats["asym_id"][0, :N_valid_tok].cpu().numpy()
    ent_tok = feats["entity_id"][0, :N_valid_tok].cpu().numpy()
    sym_tok = feats["sym_id"][0, :N_valid_tok].cpu().numpy()
    res_tok = feats["residue_index"][0, :N_valid_tok].cpu().numpy()
    mol_tok = feats["mol_type"][0, :N_valid_tok].cpu().numpy()
    ref_pos_np = feats["ref_pos"][0, :N_valid_atoms].detach().cpu().numpy().astype(np.float64)
    ref_elem_z = feats["ref_element"][0, :N_valid_atoms].argmax(dim=-1).cpu().numpy()
    ref_uid_np = feats["ref_space_uid"][0, :N_valid_atoms].cpu().numpy()

    struct_atoms = tokenized.structure.atoms
    tokens_table: List[Dict[str, Any]] = []
    atoms_table: List[Dict[str, Any]] = []
    atom_names: List[str] = []
    res_atom_maps: Dict[Tuple[int, int], Dict[str, int]] = {}
    res_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
    tok_ca_c1: Dict[int, int] = {}
    tok_rep: Dict[int, int] = {}
    tok_heavy: List[List[int]] = []
    tok_by_asym_res: Dict[Tuple[int, int], int] = {}
    toks_by_ent_res: Dict[Tuple[int, int], List[int]] = {}

    covalent_bonds: List[Dict[str, Any]] = []
    covalent_angles_13: List[Dict[str, Any]] = []
    chiral_quartets: List[Dict[str, Any]] = []
    planar_rings: List[Dict[str, Any]] = []
    piercing_rings: List[Dict[str, Any]] = []

    # Separated `ref_pos` actual conformer verification summary (including per-residue matching_conf_ids!)
    ref_pos_max_dmat_res = 0.0
    ref_pos_max_bond_res = 0.0
    ref_pos_match_count_hist: Dict[int, int] = {}
    ref_pos_matching_conf_ids_per_token: List[Dict[str, Any]] = []
    ref_pos_n_chiral_checked = 0
    unexpected_topo_undeterminables: List[str] = []

    cursor = 0
    for ti, tok in enumerate(tokenized.tokens):
        t_asym = int(tok["asym_id"])
        t_ent = int(tok["entity_id"])
        t_sym = int(tok["sym_id"])
        t_res = int(tok["res_idx"])
        t_mol = int(tok["mol_type"])
        t_rname = str(tok["res_name"])
        t_start = int(tok["atom_idx"])
        t_num = int(tok["atom_num"])
        _require(
            int(asym_tok[ti]) == t_asym
            and int(ent_tok[ti]) == t_ent
            and int(sym_tok[ti]) == t_sym
            and int(res_tok[ti]) == t_res
            and int(mol_tok[ti]) == t_mol,
            f"Token {ti} metadata mismatch vs feats",
        )
        std = ccd_standards[t_rname]
        _require(t_num == len(std["ref_atom_names"]), f"Token {ti} ({t_rname}) atom_num {t_num} != CCD {len(std['ref_atom_names'])}")

        target_bb = "CA" if t_mol == int(boltz_const.chain_type_ids["PROTEIN"]) else "C1'"
        rep_gi = int(t2rep_valid[ti])
        ctr_gi = int(t2ctr_valid[ti])
        found_bb: Optional[int] = None
        local_name_to_gi: Dict[str, int] = {}
        local_name_to_loc: Dict[str, int] = {}
        heavy_gi: List[int] = []
        t_atoms = struct_atoms[t_start : t_start + t_num]

        for loc_i, a_rec in enumerate(t_atoms):
            gi = cursor + loc_i
            aname = str(a_rec["name"])
            _require(aname == std["ref_atom_names"][loc_i], f"Token {ti} atom {loc_i} name {aname} != CCD {std['ref_atom_names'][loc_i]}")
            _require(int(a2t_valid[gi]) == ti, f"Atom {gi} atom_to_token mismatch")
            ez = int(std["elem_z"][loc_i])
            _require(int(ref_elem_z[gi]) == ez, f"Atom {gi} ref_element Z={ref_elem_z[gi]} != CCD Z={ez}")
            atom_names.append(aname)
            local_name_to_gi[aname] = gi
            local_name_to_loc[aname] = loc_i
            if not aname.startswith("H"):
                heavy_gi.append(gi)
            if aname == target_bb:
                found_bb = gi
            atoms_table.append({
                "atom_idx": gi,
                "token_idx": ti,
                "name": aname,
                "elem_z": ez,
                "asym_id": t_asym,
                "entity_id": t_ent,
                "sym_id": t_sym,
                "res_idx_0b": t_res,
                "res_name": t_rname,
                "mol_type": t_mol,
                "ref_space_uid": int(ref_uid_np[gi]),
                "is_ca_c1": bool(aname == target_bb),
                "is_rep_atom": bool(gi == rep_gi),
                "is_center_atom": bool(gi == ctr_gi),
            })

        _require(found_bb is not None, f"Missing backbone {target_bb} in token {ti}")
        tok_ca_c1[ti] = int(found_bb)
        tok_rep[ti] = rep_gi
        tok_heavy.append(heavy_gi)
        tok_by_asym_res[(t_asym, t_res)] = ti
        toks_by_ent_res.setdefault((t_ent, t_res), []).append(ti)
        res_atom_maps[(t_asym, t_res)] = local_name_to_gi
        res_meta[(t_asym, t_res)] = {"token_idx": ti, "res_name": t_rname, "mol_type": t_mol}

        tokens_table.append({
            "token_idx": ti,
            "asym_id": t_asym,
            "entity_id": t_ent,
            "sym_id": t_sym,
            "res_idx_0b": t_res,
            "res_name": t_rname,
            "mol_type": t_mol,
            "atom_start": cursor,
            "atom_num": t_num,
            "center_atom_idx": ctr_gi,
            "rep_atom_idx": rep_gi,
            "ca_c1_atom_idx": int(found_bb),
            "frames_idx_triple": [int(f_idx_np[ti, 0]), int(f_idx_np[ti, 1]), int(f_idx_np[ti, 2])],
        })

        # --- Separated `ref_pos` vs ALL N_conf conformers verification (§136.2.1) ---
        rp_res = ref_pos_np[cursor : cursor + t_num]
        rp_dmat = np.linalg.norm(rp_res[:, None, :] - rp_res[None, :, :], axis=-1)
        matching_cids: List[int] = []
        best_dmat_err = float("inf")
        best_bond_err = float("inf")
        for cid, cdmat in std["all_conf_dmat"].items():
            d_err = float(np.max(np.abs(rp_dmat - cdmat)))
            b_err = max(float(abs(rp_dmat[u, v] - cdmat[u, v])) for (u, v) in std["rdkit_edges"])
            if d_err < best_dmat_err:
                best_dmat_err = d_err
                best_bond_err = b_err
            if d_err < 1e-4 and b_err < 1e-4:
                matching_cids.append(int(cid))
        _require(
            len(matching_cids) >= 1,
            f"Token {ti} ({t_rname}): feats['ref_pos'] matched 0/{std['n_confs']} CCD conformers! "
            f"best_dmat_err={best_dmat_err:.3e}, best_bond_err={best_bond_err:.3e}",
        )
        ref_pos_max_dmat_res = max(ref_pos_max_dmat_res, best_dmat_err)
        ref_pos_max_bond_res = max(ref_pos_max_bond_res, best_bond_err)
        ref_pos_match_count_hist[len(matching_cids)] = ref_pos_match_count_hist.get(len(matching_cids), 0) + 1
        ref_pos_matching_conf_ids_per_token.append({
            "token_idx": int(ti),
            "asym_id": int(t_asym),
            "res_idx_0b": int(t_res),
            "res_name": str(t_rname),
            "matching_conf_ids": sorted(matching_cids),
        })

        # Verify chiral signs of `ref_pos` match ALL matched conformers AND build fixed-standard chiral quartets
        ch_specs = _residue_chiral_specs_local(t_rname, t_mol, local_name_to_loc)
        for ch_kind, ch_cname, (la, lb, lc, ld) in ch_specs:
            q_loc = np.array([[la, lb, lc, ld]], dtype=np.int64)
            v_def = float(_signed_vol_np(std["default_coords"], q_loc)[0])
            if abs(v_def) <= 0.10:
                unexpected_topo_undeterminables.append(f"tok{ti}_{t_rname}_{ch_cname}_small_ref_vol={v_def}")
                continue
            s_def = 1.0 if v_def > 0.0 else -1.0
            v_rp = float(_signed_vol_np(rp_res, q_loc)[0])
            _require(abs(v_rp) > 0.10, f"Token {ti} {ch_cname} ref_pos degenerate vol={v_rp}")
            for mcid in matching_cids:
                v_mc = float(_signed_vol_np(std["all_conf_coords"][mcid], q_loc)[0])
                _require(v_rp * v_mc > 0.0 and v_def * v_mc > 0.0, f"Chiral sign mismatch in token {ti} ({t_rname}) {ch_cname} conf {mcid}")
            ref_pos_n_chiral_checked += 1
            chiral_quartets.append({
                "atoms": [cursor + la, cursor + lb, cursor + lc, cursor + ld],
                "kind": ch_kind,
                "asym_id": t_asym,
                "res_idx_0b": t_res,
                "res_name": t_rname,
                "center_name": ch_cname,
                "ref_sign": float(s_def),
                "ref_abs_vol": float(abs(v_def)),
            })

        # Add intra-residue bonds & 1-3 angles using fixed `get_conformer` standards
        bond_kind = "intra_prot" if t_mol == int(boltz_const.chain_type_ids["PROTEIN"]) else "intra_rna"
        for (lu, lv) in std["rdkit_edges"]:
            ga, gb = cursor + lu, cursor + lv
            covalent_bonds.append({
                "i": min(ga, gb),
                "j": max(ga, gb),
                "kind": bond_kind,
                "d0_A": float(std["bond_d0"][(lu, lv)]),
            })
        for (la, lc, lb), th0 in sorted(std["angles_13"].items()):
            ga, gc, gb = cursor + la, cursor + lc, cursor + lb
            covalent_angles_13.append({
                "end_a": min(ga, gb),
                "center": gc,
                "end_b": max(ga, gb),
                "kind": bond_kind,
                "theta0_deg": float(th0),
            })

        # Add Family 3 planar rings (core + separate full nucleobase!)
        for pk, (p_mol_str, allowed_rns, atom_tuple) in PLANAR_CORE_SPECS.items():
            if t_mol == int(boltz_const.chain_type_ids[p_mol_str]) and t_rname in allowed_rns:
                missing_a = [an for an in atom_tuple if an not in local_name_to_gi]
                if missing_a:
                    unexpected_topo_undeterminables.append(f"planar_{pk}_tok{ti}_missing_{missing_a}")
                else:
                    group_kind = "rna_base_core" if p_mol_str == "RNA" else "prot_arom_core"
                    core_ids = [local_name_to_gi[an] for an in atom_tuple]
                    planar_rings.append({
                        "ring_uid": f"planar_{group_kind}_c{t_asym}_r{t_res}",
                        "group_kind": group_kind,
                        "spec_kind": pk,
                        "asym_id": t_asym,
                        "res_idx_0b": t_res,
                        "res_name": t_rname,
                        "atoms": core_ids,
                    })
                    if p_mol_str == "RNA":
                        exo = RNA_EXOCYCLIC_ATOMS[t_rname]
                        missing_exo = [an for an in exo if an not in local_name_to_gi]
                        if missing_exo:
                            unexpected_topo_undeterminables.append(f"planar_rna_full_tok{ti}_missing_{missing_exo}")
                        else:
                            planar_rings.append({
                                "ring_uid": f"planar_rna_base_full_c{t_asym}_r{t_res}",
                                "group_kind": "rna_base_full",
                                "spec_kind": f"rna_base_full_{t_rname}",
                                "asym_id": t_asym,
                                "res_idx_0b": t_res,
                                "res_name": t_rname,
                                "atoms": core_ids + [local_name_to_gi[an] for an in exo],
                            })

        # Add Family 4 piercing rings (frozen cyclic polygon vertex orders & fan triangles!)
        for rk, (r_mol_str, allowed_rns, poly_names) in RING_POLYGON_SPECS.items():
            if t_mol == int(boltz_const.chain_type_ids[r_mol_str]) and t_rname in allowed_rns:
                missing_p = [an for an in poly_names if an not in local_name_to_gi]
                if missing_p:
                    unexpected_topo_undeterminables.append(f"piercing_{rk}_tok{ti}_missing_{missing_p}")
                else:
                    poly_ids = [local_name_to_gi[an] for an in poly_names]
                    tris = [[poly_ids[0], poly_ids[k], poly_ids[k + 1]] for k in range(1, len(poly_ids) - 1)]
                    piercing_rings.append({
                        "ring_id": len(piercing_rings),
                        "ring_kind": rk,
                        "mol_kind": r_mol_str,
                        "asym_id": t_asym,
                        "res_idx_0b": t_res,
                        "res_name": t_rname,
                        "polygon_atoms": poly_ids,
                        "triangles": tris,
                    })

        cursor += t_num

    _require(cursor == N_valid_atoms, f"Atom cursor {cursor} != N_valid_atoms {N_valid_atoms}")
    atom_names_sha = sha256_bytes("\n".join(atom_names).encode("ascii"))
    if expected_stage1_atom_names_sha256 is not None:
        _require(
            atom_names_sha == expected_stage1_atom_names_sha256,
            f"atom_names_sha256 mismatch: {atom_names_sha} != {expected_stage1_atom_names_sha256}",
        )

    # Add inter-residue polymer bonds & COMPLETE 1-3 inter-residue angles (§136.2.3!)
    n_peptide_bonds = 0
    n_nonfirst_pro = 0
    n_rna_o3p_bonds = 0
    for (aid, rid), amap in sorted(res_atom_maps.items()):
        nxt = res_atom_maps.get((aid, rid + 1))
        if nxt is None:
            continue
        rm_cur = res_meta[(aid, rid)]
        rm_nxt = res_meta[(aid, rid + 1)]
        if rm_cur["mol_type"] == int(boltz_const.chain_type_ids["PROTEIN"]):
            _require("C" in amap and "N" in nxt, f"Missing peptide C-N at ({aid}, {rid}->{rid+1})")
            c_i, n_j = amap["C"], nxt["N"]
            covalent_bonds.append({"i": min(c_i, n_j), "j": max(c_i, n_j), "kind": "peptide_CN", "d0_A": IDEAL_PEPTIDE_CN_A})
            n_peptide_bonds += 1
            # 3 universal peptide 1-3 angles
            ca_i, o_i, ca_j = amap["CA"], amap["O"], nxt["CA"]
            c_n_ca_ideal = INTER_PROT_ANGLES_DEG["C-N-CA_PRO"] if rm_nxt["res_name"] == "PRO" else INTER_PROT_ANGLES_DEG["C-N-CA_nonPRO"]
            for (ea, cen, eb, th0) in (
                (ca_i, c_i, n_j, INTER_PROT_ANGLES_DEG["CA-C-N"]),
                (o_i, c_i, n_j, INTER_PROT_ANGLES_DEG["O-C-N"]),
                (c_i, n_j, ca_j, c_n_ca_ideal),
            ):
                covalent_angles_13.append({
                    "end_a": min(ea, eb),
                    "center": cen,
                    "end_b": max(ea, eb),
                    "kind": "inter_prot",
                    "theta0_deg": float(th0),
                })
            # CRITICAL §136.2.3: explicit C(r)-N(PRO,r+1)-CD(PRO,r+1) angle!
            if rm_nxt["res_name"] == "PRO":
                _require("CD" in nxt, f"Missing PRO CD at ({aid}, {rid+1})")
                cd_j = nxt["CD"]
                covalent_angles_13.append({
                    "end_a": min(c_i, cd_j),
                    "center": n_j,
                    "end_b": max(c_i, cd_j),
                    "kind": "inter_prot",
                    "theta0_deg": float(INTER_PROT_ANGLES_DEG["C-N-CD_PRO"]),
                })
                n_nonfirst_pro += 1
        elif rm_cur["mol_type"] == int(boltz_const.chain_type_ids["RNA"]):
            _require("O3'" in amap and "P" in nxt, f"Missing RNA O3'-P at ({aid}, {rid}->{rid+1})")
            o3_i, p_j = amap["O3'"], nxt["P"]
            covalent_bonds.append({"i": min(o3_i, p_j), "j": max(o3_i, p_j), "kind": "rna_O3P", "d0_A": IDEAL_RNA_O3P_A})
            n_rna_o3p_bonds += 1
            for (ea, cen, eb, th0) in (
                (amap["C3'"], o3_i, p_j, INTER_RNA_ANGLES_DEG["C3'-O3'-P"]),
                (o3_i, p_j, nxt["O5'"], INTER_RNA_ANGLES_DEG["O3'-P-O5'"]),
                (o3_i, p_j, nxt["OP1"], INTER_RNA_ANGLES_DEG["O3'-P-OP1"]),
                (o3_i, p_j, nxt["OP2"], INTER_RNA_ANGLES_DEG["O3'-P-OP2"]),
            ):
                covalent_angles_13.append({
                    "end_a": min(ea, eb),
                    "center": cen,
                    "end_b": max(ea, eb),
                    "kind": "inter_rna",
                    "theta0_deg": float(th0),
                })

    # Verify exact 1-3 completeness: every 2-hop path in E_cov is in covalent_angles_13!
    adj_all: Dict[int, List[int]] = {i: [] for i in range(N_valid_atoms)}
    for b in covalent_bonds:
        adj_all[b["i"]].append(b["j"])
        adj_all[b["j"]].append(b["i"])
    expected_13_keys: Set[Tuple[int, int, int]] = set()
    for cen, nbrs in adj_all.items():
        ns = sorted(set(nbrs))
        for a_k in range(len(ns)):
            for b_k in range(a_k + 1, len(ns)):
                expected_13_keys.add((ns[a_k], cen, ns[b_k]))
    built_13_keys = {(a["end_a"], a["center"], a["end_b"]) for a in covalent_angles_13}
    _require(
        built_13_keys == expected_13_keys,
        f"1-3 angle graph incomplete! missing={len(expected_13_keys - built_13_keys)}, extra={len(built_13_keys - expected_13_keys)}",
    )
    inter_prot_count = sum(1 for a in covalent_angles_13 if a["kind"] == "inter_prot")
    inter_rna_count = sum(1 for a in covalent_angles_13 if a["kind"] == "inter_rna")
    _require(inter_prot_count == 3 * n_peptide_bonds + n_nonfirst_pro, "inter_prot angle count formula mismatch")
    _require(inter_rna_count == 4 * n_rna_o3p_bonds, "inter_rna angle count formula mismatch")

    covalent_bonds.sort(key=lambda b: (b["i"], b["j"]))
    covalent_angles_13.sort(key=lambda a: (a["center"], a["end_a"], a["end_b"]))

    # Select binding SHAs that can be reconstructed purely from sidecar without Boltz2Featurizer
    reconstructible_keys = (
        "atom_pad_mask",
        "token_pad_mask",
        "atom_to_token",
        "token_to_rep_atom",
        "token_to_center_atom",
        "frames_idx",
        "asym_id",
        "entity_id",
        "sym_id",
        "residue_index",
        "mol_type",
        "res_type",
        "ref_element",
        "ref_space_uid",
    )
    sidecar_binding_shas = {k: shared_shas[k] for k in reconstructible_keys}
    sidecar_binding_shas["atom_names_sha256"] = atom_names_sha
    sidecar_binding_shas["shared_feats_base_digest"] = shared_digest

    sidecar = {
        "schema": "phase5_card3_stage1b_ref_free_topology_sidecar_v2",
        "dimensions": {
            "n_valid_tokens": N_valid_tok,
            "t_pad": T_pad,
            "n_valid_atoms": N_valid_atoms,
            "a_pad": A_pad,
            "valid_prefix_contiguous": True,
            "padding_is_trailing_zeros": True,
        },
        "hash_serialization_spec": {
            "atom_names_sha256": "sha256('\\n'.join(atom['name'] for atom in atoms).encode('ascii'))",
            "tensor_sha256": "sha256(f'{t.dtype}|{shape_csv}|'.encode('ascii') + t.contiguous().numpy().tobytes())",
            "reconstructible_tensor_dtypes": {
                "atom_pad_mask": "torch.float32",
                "token_pad_mask": "torch.float32",
                "atom_to_token": "torch.int64",
                "token_to_rep_atom": "torch.int64",
                "token_to_center_atom": "torch.int64",
                "frames_idx": "torch.int64",
                "asym_id": "torch.int64",
                "entity_id": "torch.int64",
                "sym_id": "torch.int64",
                "residue_index": "torch.int64",
                "mol_type": "torch.int64",
                "res_type": "torch.int64",
                "ref_element": "torch.int64",
                "ref_space_uid": "torch.int64",
            },
        },
        "ccd_reference_policy": {
            "diagnostic_standards_conformer": "get_conformer(mol) (conformer ID 0 of each local mol_dir/{res_name}.pkl)",
            "ccd_mol_pkl_shas": ccd_mol_pkl_shas,
            "inter_residue_ideals": {
                "peptide_CN_A": IDEAL_PEPTIDE_CN_A,
                "rna_O3P_A": IDEAL_RNA_O3P_A,
                "inter_prot_angles_deg": INTER_PROT_ANGLES_DEG,
                "inter_rna_angles_deg": INTER_RNA_ANGLES_DEG,
            },
            "ref_pos_conformer_consistency_audit": {
                "summary": "Intra-residue distance matrices and determinable chiral signs in feats['ref_pos'] match >=1 local CCD conformer per residue (does NOT infer every residue underwent SO(3) random rotation).",
                "n_ccd_canonical_residues_audited": 24,
                "n_ccd_canonical_conformers_audited": 240,
                "max_pairwise_dist_residual_A": ref_pos_max_dmat_res,
                "max_bond_residual_A": ref_pos_max_bond_res,
                "matching_conformer_multiplicity_hist": {str(k): v for k, v in sorted(ref_pos_match_count_hist.items())},
                "matching_conf_ids_per_token": ref_pos_matching_conf_ids_per_token,
                "n_determinable_chiral_centers_checked": ref_pos_n_chiral_checked,
                "rdkit_vs_lt1p95_verified_all_24x10_conformers": True,
            },
        },
        "stage1_binding_shas": sidecar_binding_shas,
        "counts": {
            "n_covalent_bonds": len(covalent_bonds),
            "n_peptide_bonds": n_peptide_bonds,
            "n_nonfirst_pro": n_nonfirst_pro,
            "n_rna_o3p_bonds": n_rna_o3p_bonds,
            "n_covalent_angles_13": len(covalent_angles_13),
            "n_inter_prot_angles": inter_prot_count,
            "n_inter_rna_angles": inter_rna_count,
            "n_chiral_quartets": len(chiral_quartets),
            "n_planar_rings": len(planar_rings),
            "n_piercing_rings": len(piercing_rings),
            "unexpected_topo_undeterminables": unexpected_topo_undeterminables,
        },
        "tokens": tokens_table,
        "atoms": atoms_table,
        "covalent_bonds": covalent_bonds,
        "covalent_angles_13": covalent_angles_13,
        "chiral_quartets": chiral_quartets,
        "planar_rings": planar_rings,
        "piercing_rings": piercing_rings,
    }

    # Verify standalone sidecar rebuild immediately!
    verify_sidecar_standalone_rebuild(sidecar, expected_shas=sidecar_binding_shas)

    # Precompute fast NumPy lookup structures for runtime evaluation
    chain_bb_atoms: Dict[int, np.ndarray] = {0: [], 1: [], 2: []}  # type: ignore[dict-item]
    for tok_rec in tokens_table:
        chain_bb_atoms[int(tok_rec["asym_id"])].append(int(tok_rec["ca_c1_atom_idx"]))
    chain_bb_atoms_np = {cid: np.array(idxs, dtype=np.int64) for cid, idxs in chain_bb_atoms.items()}

    runtime_topo = {
        "n_valid_tokens": N_valid_tok,
        "t_pad": T_pad,
        "n_valid_atoms": N_valid_atoms,
        "a_pad": A_pad,
        "atom_names": atom_names,
        "atom_names_sha256": atom_names_sha,
        "atom_asym_np": np.array([a["asym_id"] for a in atoms_table], dtype=np.int64),
        "atom_ent_np": np.array([a["entity_id"] for a in atoms_table], dtype=np.int64),
        "atom_res_np": np.array([a["res_idx_0b"] for a in atoms_table], dtype=np.int64),
        "atom_is_p_np": np.array([a["mol_type"] == int(boltz_const.chain_type_ids["PROTEIN"]) for a in atoms_table], dtype=bool),
        "atom_is_r_np": np.array([a["mol_type"] == int(boltz_const.chain_type_ids["RNA"]) for a in atoms_table], dtype=bool),
        "atom_res_name": [a["res_name"] for a in atoms_table],
        "tok_ca_c1_atom": tok_ca_c1,
        "tok_rep_atom": tok_rep,
        "tok_heavy_atoms": tok_heavy,
        "chain_bb_atoms_np": chain_bb_atoms_np,
        "tok_by_asym_res": tok_by_asym_res,
        "toks_by_ent_res": toks_by_ent_res,
        "res_atom_maps": res_atom_maps,
        "res_meta": res_meta,
        "covalent_bonds": covalent_bonds,
        "covalent_angles_13": covalent_angles_13,
        "chiral_quartets": chiral_quartets,
        "planar_rings": planar_rings,
        "piercing_rings": piercing_rings,
        "unexpected_topo_undeterminables": unexpected_topo_undeterminables,
        "prot_len": len(prot_seq),
        "rna_len": len(rna_seq),
    }

    return {
        "feats": feats,
        "shared_shas": shared_shas,
        "shared_digest": shared_digest,
        "msa_audit": msa_audit,
        "sidecar": sidecar,
        "runtime_topo": runtime_topo,
    }


def verify_sidecar_standalone_rebuild(
    sidecar: Mapping[str, Any],
    *,
    expected_shas: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Independently reconstruct 14 Boltz-2 feature tensors + `atom_names_sha256` purely from
    sidecar JSON arrays (ZERO Boltz2Featurizer calls, ZERO blind SHA copying!) and verify match.
    """
    dims = sidecar["dimensions"]
    N_tok = int(dims["n_valid_tokens"])
    T_pad = int(dims["t_pad"])
    N_at = int(dims["n_valid_atoms"])
    A_pad = int(dims["a_pad"])
    tokens = sidecar["tokens"]
    atoms = sidecar["atoms"]
    _require(len(tokens) == N_tok and len(atoms) == N_at, "Sidecar token/atom length mismatch")

    atom_names = [str(a["name"]) for a in atoms]
    rebuilt_shas: Dict[str, str] = {
        "atom_names_sha256": sha256_bytes("\n".join(atom_names).encode("ascii")),
    }

    atom_pad_mask = torch.zeros((1, A_pad), dtype=torch.float32)
    atom_pad_mask[0, :N_at] = 1.0
    token_pad_mask = torch.zeros((1, T_pad), dtype=torch.float32)
    token_pad_mask[0, :N_tok] = 1.0
    atom_to_token = torch.zeros((1, A_pad, T_pad), dtype=torch.int64)
    token_to_rep_atom = torch.zeros((1, T_pad, A_pad), dtype=torch.int64)
    token_to_center_atom = torch.zeros((1, T_pad, A_pad), dtype=torch.int64)
    frames_idx = torch.zeros((1, 1, T_pad, 3), dtype=torch.int64)
    asym_id = torch.zeros((1, T_pad), dtype=torch.int64)
    entity_id = torch.zeros((1, T_pad), dtype=torch.int64)
    sym_id = torch.zeros((1, T_pad), dtype=torch.int64)
    residue_index = torch.zeros((1, T_pad), dtype=torch.int64)
    mol_type = torch.zeros((1, T_pad), dtype=torch.int64)
    res_type = torch.zeros((1, T_pad, len(boltz_const.tokens)), dtype=torch.int64)
    ref_element = torch.zeros((1, A_pad, 128), dtype=torch.int64)
    ref_space_uid = torch.zeros((1, A_pad), dtype=torch.int64)

    for tok in tokens:
        ti = int(tok["token_idx"])
        asym_id[0, ti] = int(tok["asym_id"])
        entity_id[0, ti] = int(tok["entity_id"])
        sym_id[0, ti] = int(tok["sym_id"])
        residue_index[0, ti] = int(tok["res_idx_0b"])
        mol_type[0, ti] = int(tok["mol_type"])
        res_type[0, ti, int(boltz_const.token_ids[str(tok["res_name"])])] = 1
        token_to_rep_atom[0, ti, int(tok["rep_atom_idx"])] = 1
        token_to_center_atom[0, ti, int(tok["center_atom_idx"])] = 1
        ft = tok["frames_idx_triple"]
        frames_idx[0, 0, ti, 0] = int(ft[0])
        frames_idx[0, 0, ti, 1] = int(ft[1])
        frames_idx[0, 0, ti, 2] = int(ft[2])

    for a in atoms:
        ai = int(a["atom_idx"])
        atom_to_token[0, ai, int(a["token_idx"])] = 1
        ref_element[0, ai, int(a["elem_z"])] = 1
        ref_space_uid[0, ai] = int(a["ref_space_uid"])

    rebuilt_tensors = {
        "atom_pad_mask": atom_pad_mask,
        "token_pad_mask": token_pad_mask,
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": token_to_rep_atom,
        "token_to_center_atom": token_to_center_atom,
        "frames_idx": frames_idx,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "residue_index": residue_index,
        "mol_type": mol_type,
        "res_type": res_type,
        "ref_element": ref_element,
        "ref_space_uid": ref_space_uid,
    }
    for k, t in rebuilt_tensors.items():
        rebuilt_shas[k] = sha256_tensor(t)

    ref_shas = expected_shas if expected_shas is not None else sidecar["stage1_binding_shas"]
    for k, val in rebuilt_shas.items():
        if k in ref_shas:
            _require(val == ref_shas[k], f"Standalone sidecar rebuild SHA mismatch on `{k}`: {val} != {ref_shas[k]}")
    return rebuilt_shas


# ---------------------------------------------------------------------------
# 4. Part A — Exact Legacy FP32 Stage-1 Replay & FP32-vs-FP64 Boundary Audit
# ---------------------------------------------------------------------------

def proper_kabsch_rmsd_np(p_xyz: np.ndarray, q_xyz: np.ndarray) -> float:
    """Proper SO(3) Kabsch RMSD (`det(R) = +1`) in FP64."""
    p = np.asarray(p_xyz, dtype=np.float64)
    q = np.asarray(q_xyz, dtype=np.float64)
    _require(p.shape == q.shape and p.ndim == 2 and p.shape[1] == 3 and p.shape[0] >= 3, f"Bad Kabsch shapes: {p.shape}")
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    H = pc.T @ qc
    U, _S, Vt = np.linalg.svd(H)
    d = float(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    R = Vt.T @ D @ U.T
    _require(abs(float(np.linalg.det(R)) - 1.0) < 1e-6, "Kabsch rotation det != +1")
    p_rot = pc @ R.T
    return float(np.sqrt(np.mean(np.sum((p_rot - qc) ** 2, axis=-1))))


def protein_rna_close_pair_set_typed(
    xyz_valid: np.ndarray,
    is_p_np: np.ndarray,
    is_r_np: np.ndarray,
    *,
    cutoff: float = CLOSE_CONTACT_CUTOFF_A,
) -> Set[Tuple[int, int]]:
    """Exact Stage-1 `protein_rna_close_pair_set` preserving caller dtype (FP32 or FP64)."""
    p_idx = np.where(is_p_np)[0]
    r_idx = np.where(is_r_np)[0]
    if len(p_idx) == 0 or len(r_idx) == 0:
        return set()
    tp = cKDTree(xyz_valid[p_idx])
    tr = cKDTree(xyz_valid[r_idx])
    nbrs = tp.query_ball_tree(tr, r=float(cutoff))
    out: Set[Tuple[int, int]] = set()
    for kp, r_list in enumerate(nbrs):
        if not r_list:
            continue
        pa = int(p_idx[kp])
        px = xyz_valid[pa]
        for mr in r_list:
            ra = int(r_idx[mr])
            d = float(np.linalg.norm(px - xyz_valid[ra]))
            if d < float(cutoff):
                out.add((min(pa, ra), max(pa, ra)))
    return out


def same_type_nonlocal_pair_set_fp64(
    xyz_fp64: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    atom_names: Sequence[str],
    cutoff: float = CLOSE_CONTACT_CUTOFF_A,
) -> Set[Tuple[int, int]]:
    """FP64 mirror of Stage-1 `same_type_nonlocal_pair_set` for FP32-vs-FP64 boundary comparison."""
    pairs = cKDTree(xyz_fp64).query_pairs(float(cutoff) + 1e-6, output_type="ndarray")
    if len(pairs) == 0:
        return set()
    i, j = pairs.T
    dists = np.linalg.norm(xyz_fp64[i] - xyz_fp64[j], axis=-1)
    m = (dists < float(cutoff)) & ((is_p[i] & is_p[j]) | (is_r[i] & is_r[j])) & ((asym_a[i] != asym_a[j]) | (np.abs(res_a[i] - res_a[j]) > 1))
    out: Set[Tuple[int, int]] = set()
    for a, b, d in zip(i[m].tolist(), j[m].tolist(), dists[m].tolist()):
        if atom_names[a] == "SG" and atom_names[b] == "SG" and (1.75 <= d <= 2.25):
            continue
        out.add((min(a, b), max(a, b)))
    return out


def canonicalize_and_sort_restraints(
    restraints: Sequence[Mapping[str, Any]],
    *,
    entity_lengths: Optional[Mapping[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Exact Stage-1 v2 (`2bc4a130` L578-587) restraint normalization, defaults & ascending sort."""
    norm_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(restraints):
        ea, ra = int(r["entity_a"]), int(r["res_a"])
        eb, rb = int(r["entity_b"]), int(r["res_b"])
        _require(ra >= 1 and rb >= 1, f"Restraint {idx} residue indices must be 1-based >= 1")
        if entity_lengths is not None:
            _require(ea in entity_lengths and eb in entity_lengths, f"Unknown entity in restraint {idx}")
            _require(1 <= ra <= int(entity_lengths[ea]) and 1 <= rb <= int(entity_lengths[eb]), f"Restraint {idx} out of bounds")
        row = dict(r)
        row["entity_a"] = ea
        row["res_a"] = ra
        row["entity_b"] = eb
        row["res_b"] = rb
        row["upper_A"] = float(r.get("upper_A", D_UPPER_A))
        row["weight"] = float(r.get("weight", 1.0))
        norm_rows.append(row)
    norm_rows.sort(key=lambda r: (r["entity_a"], r["res_a"], r["entity_b"], r["res_b"]))
    pairs = [(r["entity_a"], r["res_a"], r["entity_b"], r["res_b"]) for r in norm_rows]
    _require(len(set(pairs)) == len(pairs), f"Duplicate pair in restraints: {pairs}")
    return norm_rows


def _restraint_canonical_tuples(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[int, int, int, int, float, float]]:
    return [
        (int(r["entity_a"]), int(r["res_a"]), int(r["entity_b"]), int(r["res_b"]), float(r.get("upper_A", D_UPPER_A)), float(r.get("weight", 1.0)))
        for r in rows
    ]


def build_packet_restraint_evaluators(
    restraints: Sequence[Mapping[str, Any]],
    topo: Mapping[str, Any],
    *,
    denom_k: float = DENOM_K,
    huber_delta_A: float = HUBER_DELTA_A,
) -> Dict[str, Any]:
    """Exact Stage-1 restraint evaluators (`CopySymmetricDistancePotential` + FP64 specs + heavy-atom specs)."""
    toks_by_ent_res = topo["toks_by_ent_res"]
    tok_by_asym_res = topo["tok_by_asym_res"]
    tok_ca_c1 = topo["tok_ca_c1_atom"]
    tok_rep = topo["tok_rep_atom"]
    tok_heavy = topo["tok_heavy_atoms"]

    ca_c1_r, rep_r, cA_r, cB_r, heavy_specs = [], [], [], [], []
    fp64_specs_ca, fp64_specs_rep, fp64_specs_cA, fp64_specs_cB = [], [], [], []
    for idx, r in enumerate(restraints):
        ea, ra_1b = int(r["entity_a"]), int(r["res_a"])
        eb, rb_1b = int(r["entity_b"]), int(r["res_b"])
        upper_A = float(r.get("upper_A", D_UPPER_A))
        weight = float(r.get("weight", 1.0))
        toks_a = sorted(toks_by_ent_res[(ea, ra_1b - 1)])
        toks_b = sorted(toks_by_ent_res[(eb, rb_1b - 1)])
        _require(len(toks_a) == 2 and len(toks_b) == 1, f"Bad copy counts ({len(toks_a)}, {len(toks_b)})")
        ca_a = tuple(tok_ca_c1[t] for t in toks_a)
        c1_b = tuple(tok_ca_c1[t] for t in toks_b)
        rep_a = tuple(tok_rep[t] for t in toks_a)
        rep_b = tuple(tok_rep[t] for t in toks_b)
        ta_A = tok_by_asym_res[(0, ra_1b - 1)]
        ta_B = tok_by_asym_res[(1, ra_1b - 1)]
        tb_R = tok_by_asym_res[(2, rb_1b - 1)]
        ca_c1_r.append(CopySymmetricRestraint(ca_a, c1_b, upper_A, weight, f"r{idx}"))
        rep_r.append(CopySymmetricRestraint(rep_a, rep_b, upper_A, weight, f"r{idx}"))
        cA_r.append(CopySymmetricRestraint((tok_ca_c1[ta_A],), (tok_ca_c1[tb_R],), upper_A, weight, f"r{idx}_A"))
        cB_r.append(CopySymmetricRestraint((tok_ca_c1[ta_B],), (tok_ca_c1[tb_R],), upper_A, weight, f"r{idx}_B"))
        fp64_specs_ca.append((ca_a, c1_b, upper_A, weight))
        fp64_specs_rep.append((rep_a, rep_b, upper_A, weight))
        fp64_specs_cA.append(((tok_ca_c1[ta_A],), (tok_ca_c1[tb_R],), upper_A, weight))
        fp64_specs_cB.append(((tok_ca_c1[ta_B],), (tok_ca_c1[tb_R],), upper_A, weight))
        heavy_specs.append({
            "heavy_a_copies": [np.array(tok_heavy[t], dtype=np.int64) for t in toks_a],
            "heavy_b_copies": [np.array(tok_heavy[t], dtype=np.int64) for t in toks_b],
            "upper_A": upper_A,
            "weight": weight,
        })
    return {
        "pot_ca_c1": CopySymmetricDistancePotential(ca_c1_r, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "pot_rep": CopySymmetricDistancePotential(rep_r, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "pot_copyA": CopySymmetricDistancePotential(cA_r, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "pot_copyB": CopySymmetricDistancePotential(cB_r, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "fp64_specs_ca": fp64_specs_ca,
        "fp64_specs_rep": fp64_specs_rep,
        "fp64_specs_cA": fp64_specs_cA,
        "fp64_specs_cB": fp64_specs_cB,
        "heavy_specs": heavy_specs,
        "denom_k": float(denom_k),
        "huber_delta_A": float(huber_delta_A),
    }


def eval_copy_sym_huber_fp64(
    xyz_fp64: np.ndarray,
    specs: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], float, float]],
    *,
    denom_k: float = DENOM_K,
    huber_delta_A: float = HUBER_DELTA_A,
) -> Tuple[float, int]:
    """Independent true-FP64 copy-symmetric Huber loss (A^2) and sat count (`d <= upper_A`)."""
    total = 0.0
    sat = 0
    for atoms_a, atoms_b, upper_A, weight in specs:
        best_d = float("inf")
        for ia in atoms_a:
            xa = xyz_fp64[ia]
            for ib in atoms_b:
                d = float(np.linalg.norm(xa - xyz_fp64[ib]))
                if d < best_d:
                    best_d = d
        if best_d <= upper_A:
            sat += 1
        excess = max(0.0, best_d - upper_A)
        if excess <= huber_delta_A:
            loss_i = 0.5 * excess * excess
        else:
            loss_i = huber_delta_A * (excess - 0.5 * huber_delta_A)
        total += float(weight) * loss_i
    return float(total / float(denom_k)), int(sat)


def eval_heavy_atom_min_dist_huber_typed(
    xyz_valid: np.ndarray,
    heavy_specs: Sequence[Mapping[str, Any]],
    *,
    denom_k: float = DENOM_K,
    huber_delta_A: float = HUBER_DELTA_A,
) -> Tuple[float, int]:
    total = 0.0
    sat = 0
    for sp in heavy_specs:
        best_d = float("inf")
        for ia in sp["heavy_a_copies"]:
            xa = xyz_valid[ia]
            for ib in sp["heavy_b_copies"]:
                d_ab = float(np.linalg.norm(xa[:, None, :] - xyz_valid[ib][None, :, :], axis=-1).min())
                if d_ab < best_d:
                    best_d = d_ab
        upper = float(sp["upper_A"])
        if best_d <= upper:
            sat += 1
        excess = max(0.0, best_d - upper)
        loss_i = 0.5 * excess * excess if excess <= huber_delta_A else huber_delta_A * (excess - 0.5 * huber_delta_A)
        total += float(sp["weight"]) * loss_i
    return float(total / float(denom_k)), int(sat)


def reverify_stage1_legacy_fp32_from_raw_coords(
    *,
    stage1_lock: Mapping[str, Any],
    raw_coords_dict: Mapping[str, torch.Tensor],
    r2_coords_dict: Mapping[str, torch.Tensor],
    packets_by_id: Mapping[str, Mapping[str, Any]],
    topo: Mapping[str, Any],
    expected_pids: Sequence[str] = SELECTED_9N9C_PIDS,
    expected_S: int = EXPECTED_MULTIPLICITY,
    expected_a_pad: Optional[int] = None,
    expected_n_unique_groups: int = 16,
    expected_duplicate_pairs: Sequence[Tuple[str, str]] = EXPECTED_DUPLICATE_ARM_PAIRS,
) -> Dict[str, Any]:
    """Gate `G_REVERIFY_S1`: independent raw-coordinate replay under exact Stage-1 v2 FP32 semantics
    (delta=4.0, upper=18.0, denom_k=5.0, canonical sorted C restraints, production `formal_coord_shas`
    & 1-key dict `r2_repeat_coord_shas`, ZERO self-derived cardinalities!) PLUS parallel true-FP64
    Huber & close-contact boundary audit.
    """
    N_valid = int(topo["n_valid_atoms"])
    A_pad = int(topo["a_pad"])
    if expected_a_pad is not None:
        _require(A_pad == int(expected_a_pad), f"G_TOPO: A_pad {A_pad} != expected {expected_a_pad}")

    exp_pids_list = list(expected_pids)
    _require(list(stage1_lock["packet_ids"]) == exp_pids_list, f"G_TOPO: packet_ids {stage1_lock['packet_ids']} != expected {exp_pids_list}")
    pids = exp_pids_list
    expected_arm_keys = ["U", "B"] + [f"{pid}__{role}" for pid in pids for role in ("C_A", "C_B", "W_A", "W_B")]
    _require(len(expected_arm_keys) == 18, "Expected 18 formal arms")
    _require(set(raw_coords_dict.keys()) == set(expected_arm_keys), f"Raw coords keys mismatch: {sorted(raw_coords_dict.keys())}")

    # Exact Stage-1 v2 production schema (`formal_coord_shas` 18 keys, `r2_repeat_coord_shas` 1 key; NO aliases!)
    cba = stage1_lock["coord_bundle_audit"]
    _require("formal_coord_shas" in cba and "r2_repeat_coord_shas" in cba, "Missing formal_coord_shas / r2_repeat_coord_shas in Stage-1 coord_bundle_audit")
    formal_shas = cba["formal_coord_shas"]
    r2_shas = cba["r2_repeat_coord_shas"]
    _require(set(formal_shas.keys()) == set(expected_arm_keys) and len(formal_shas) == 18, f"formal_coord_shas key set mismatch ({len(formal_shas)})")

    exp_shape = (int(expected_S), A_pad, 3)
    arm_sha_by_key: Dict[str, str] = {}
    unique_group_by_sha: Dict[str, str] = {}
    unique_group_members: Dict[str, List[str]] = {}
    for k in expected_arm_keys:
        t = raw_coords_dict[k]
        _require(torch.is_tensor(t) and t.dtype == torch.float32 and tuple(t.shape) == exp_shape, f"Bad coord tensor {k}: {tuple(t.shape) if torch.is_tensor(t) else type(t)} vs {exp_shape}")
        _require(bool(torch.isfinite(t).all().item()), f"Non-finite coordinates in {k}!")
        sha = sha256_tensor(t)
        arm_sha_by_key[k] = sha
        _require(sha == formal_shas[k], f"Coord SHA mismatch for {k}: {sha} != {formal_shas[k]}")
        if sha not in unique_group_by_sha:
            gid = f"ug_{len(unique_group_by_sha):02d}__{k}"
            unique_group_by_sha[sha] = gid
            unique_group_members[gid] = []
        unique_group_members[unique_group_by_sha[sha]].append(k)

    # Hard assertion on exact unique-group count AND exact duplicate arm pair structure!
    _require(
        len(unique_group_members) == int(expected_n_unique_groups),
        f"Expected exactly {expected_n_unique_groups} unique arm coord groups, got {len(unique_group_members)}: {unique_group_members}",
    )
    actual_dup_groups = sorted(tuple(sorted(ms)) for ms in unique_group_members.values() if len(ms) > 1)
    expected_dup_groups = sorted(tuple(sorted(p)) for p in expected_duplicate_pairs)
    _require(
        actual_dup_groups == expected_dup_groups,
        f"Duplicate arm coord groups {actual_dup_groups} != expected {expected_dup_groups}!",
    )

    # Strict R2 dict unwrapping (`r2_repeat_excluded_coords.pt` MUST be 1-key dict `{"pkt_01__C_A__R2_REPEAT": tensor}`)
    _require(isinstance(r2_coords_dict, Mapping), f"r2_repeat_excluded_coords.pt must be dict, got {type(r2_coords_dict).__name__}")
    _require(list(r2_coords_dict.keys()) == [R2_REPEAT_DICT_KEY], f"Expected exact R2 dict key [{R2_REPEAT_DICT_KEY}], got {list(r2_coords_dict.keys())}")
    _require(list(r2_shas.keys()) == [R2_REPEAT_DICT_KEY], f"Expected exact r2_repeat_coord_shas key [{R2_REPEAT_DICT_KEY}], got {list(r2_shas.keys())}")
    r2_coords_tensor = r2_coords_dict[R2_REPEAT_DICT_KEY]
    _require(torch.is_tensor(r2_coords_tensor) and r2_coords_tensor.dtype == torch.float32 and tuple(r2_coords_tensor.shape) == exp_shape, "R2 tensor shape/dtype mismatch")
    _require(bool(torch.isfinite(r2_coords_tensor).all().item()), "Non-finite R2 coords")
    r2_sha = sha256_tensor(r2_coords_tensor)
    _require(r2_sha == r2_shas[R2_REPEAT_DICT_KEY], f"R2 coord SHA mismatch: {r2_sha} != {r2_shas[R2_REPEAT_DICT_KEY]}")
    _require(r2_sha == formal_shas[R2_REPEAT_ARM_KEY], f"R2 coord SHA {r2_sha} != first-run {R2_REPEAT_ARM_KEY} SHA {formal_shas[R2_REPEAT_ARM_KEY]}")
    _require(torch.equal(r2_coords_tensor, raw_coords_dict[R2_REPEAT_ARM_KEY]), f"R2 tensor NOT byte-identical to {R2_REPEAT_ARM_KEY}!")

    S = int(expected_S)
    # Precompute `U` FP32 & FP64 close-contact sets
    x_u_f32 = raw_coords_dict["U"][:, :N_valid, :].detach().cpu().numpy().astype(np.float32)
    x_u_f64 = x_u_f32.astype(np.float64)
    x_b_f32 = raw_coords_dict["B"][:, :N_valid, :].detach().cpu().numpy().astype(np.float32)
    sn_u_f32: List[Set[Tuple[int, int]]] = []
    pr_u_f32: List[Set[Tuple[int, int]]] = []
    sn_u_f64: List[Set[Tuple[int, int]]] = []
    pr_u_f64: List[Set[Tuple[int, int]]] = []
    for s in range(S):
        sn_u_f32.append(same_type_nonlocal_pair_set(x_u_f32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], topo["atom_asym_np"], topo["atom_res_np"], atom_names=topo["atom_names"], cutoff=CLOSE_CONTACT_CUTOFF_A))
        pr_u_f32.append(protein_rna_close_pair_set_typed(x_u_f32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=CLOSE_CONTACT_CUTOFF_A))
        sn_u_f64.append(same_type_nonlocal_pair_set_fp64(x_u_f64[s], topo["atom_is_p_np"], topo["atom_is_r_np"], topo["atom_asym_np"], topo["atom_res_np"], topo["atom_names"], cutoff=CLOSE_CONTACT_CUTOFF_A))
        pr_u_f64.append(protein_rna_close_pair_set_typed(x_u_f64[s], topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=CLOSE_CONTACT_CUTOFF_A))

    # Compute all 90 (arm, sample) geometry & close-contact records
    chain_bb = topo["chain_bb_atoms_np"]
    geom_90: Dict[str, List[Dict[str, Any]]] = {}
    pr_sets_f32_by_arm: Dict[str, List[Set[Tuple[int, int]]]] = {}
    pr_sets_f64_by_arm: Dict[str, List[Set[Tuple[int, int]]]] = {}
    fp32_vs_fp64_boundary_flips: List[Dict[str, Any]] = []

    for ak in expected_arm_keys:
        xa_f32 = raw_coords_dict[ak][:, :N_valid, :].detach().cpu().numpy().astype(np.float32)
        xa_f64 = xa_f32.astype(np.float64)
        arm_rows: List[Dict[str, Any]] = []
        pr_list_32: List[Set[Tuple[int, int]]] = []
        pr_list_64: List[Set[Tuple[int, int]]] = []
        for s in range(S):
            per_chain = {str(cid): proper_kabsch_rmsd_np(xa_f32[s][chain_bb[cid]], x_u_f32[s][chain_bb[cid]]) for cid in (0, 1, 2)}
            mean_chain = float(np.mean([per_chain["0"], per_chain["1"], per_chain["2"]]))
            glob_u = proper_kabsch_rmsd_np(xa_f32[s], x_u_f32[s])
            glob_b = proper_kabsch_rmsd_np(xa_f32[s], x_b_f32[s])

            sn32 = same_type_nonlocal_pair_set(xa_f32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], topo["atom_asym_np"], topo["atom_res_np"], atom_names=topo["atom_names"], cutoff=CLOSE_CONTACT_CUTOFF_A)
            pr32 = protein_rna_close_pair_set_typed(xa_f32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=CLOSE_CONTACT_CUTOFF_A)
            sn64 = same_type_nonlocal_pair_set_fp64(xa_f64[s], topo["atom_is_p_np"], topo["atom_is_r_np"], topo["atom_asym_np"], topo["atom_res_np"], topo["atom_names"], cutoff=CLOSE_CONTACT_CUTOFF_A)
            pr64 = protein_rna_close_pair_set_typed(xa_f64[s], topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=CLOSE_CONTACT_CUTOFF_A)
            pr_list_32.append(pr32)
            pr_list_64.append(pr64)

            if sn32 != sn64 or pr32 != pr64:
                fp32_vs_fp64_boundary_flips.append({
                    "arm_key": ak,
                    "sample_idx": int(s),
                    "sn_only_fp32": [list(p) for p in sorted(sn32 - sn64)],
                    "sn_only_fp64": [list(p) for p in sorted(sn64 - sn32)],
                    "pr_only_fp32": [list(p) for p in sorted(pr32 - pr64)],
                    "pr_only_fp64": [list(p) for p in sorted(pr64 - pr32)],
                })

            sn_add = sn32 - sn_u_f32[s]
            sn_ret = sn32 & sn_u_f32[s]
            sn_dis = sn_u_f32[s] - sn32
            pr_add = pr32 - pr_u_f32[s]
            pr_ret = pr32 & pr_u_f32[s]
            pr_dis = pr_u_f32[s] - pr32

            arm_rows.append({
                "sample_idx": int(s),
                "per_chain_bb_rmsd_vs_U": per_chain,
                "mean_chain_bb_rmsd_vs_U": mean_chain,
                "global_valid_atom_rmsd_vs_U": glob_u,
                "global_valid_atom_rmsd_vs_B": glob_b,
                "sn_lt15_total": len(sn32),
                "sn_lt15_added_vs_U": len(sn_add),
                "sn_lt15_retained_vs_U": len(sn_ret),
                "sn_lt15_disappeared_vs_U": len(sn_dis),
                "sn_lt15_net_vs_U": int(len(sn_add) - len(sn_dis)),
                "pr_lt15_total": len(pr32),
                "pr_lt15_added_vs_U": len(pr_add),
                "pr_lt15_retained_vs_U": len(pr_ret),
                "pr_lt15_disappeared_vs_U": len(pr_dis),
                "pr_lt15_net_vs_U": int(len(pr_add) - len(pr_dis)),
                "sn_lt15_total_fp64": len(sn64),
                "pr_lt15_total_fp64": len(pr64),
                "pr_lt15_pairs_fp64": [[int(a), int(b)] for a, b in sorted(pr64)],
            })
        geom_90[ak] = arm_rows
        pr_sets_f32_by_arm[ak] = pr_list_32
        pr_sets_f64_by_arm[ak] = pr_list_64

    # Re-verify ALL 120 archived L3 slots + 40 W_self slots (Legacy FP32 AND parallel true-FP64 Huber!)
    max_huber_diff = 0.0
    max_rmsd_diff = 0.0
    max_int_diff = 0
    max_fp32_vs_fp64_huber_diff = 0.0
    fp32_vs_fp64_sat_flips: List[Dict[str, Any]] = []
    n_l3_slots_checked = 0
    n_w_self_checked = 0
    canonical_restraints_by_pid: Dict[str, Dict[str, Any]] = {}
    ent_lens = {0: int(topo["prot_len"]), 1: int(topo["rna_len"])}

    for pid in pids:
        pkt = packets_by_id[pid]
        denom_k_pkt = float(pkt.get("denom_k", DENOM_K))
        _require(abs(denom_k_pkt - DENOM_K) <= 1e-12, f"Unexpected denom_k={denom_k_pkt} != {DENOM_K}")
        c_sorted_calc = canonicalize_and_sort_restraints(pkt["restraints"], entity_lengths=ent_lens)
        mw = stage1_lock["mismatch_w_audits"][pid]
        _require("c_sorted_restraints" in mw and "w_restraints" in mw, f"Missing c_sorted_restraints / w_restraints in mismatch_w_audits[{pid}]")
        c_sorted_lock = mw["c_sorted_restraints"]
        _require(
            _restraint_canonical_tuples(c_sorted_calc) == _restraint_canonical_tuples(c_sorted_lock),
            f"G_TOPO: canonical sorted C restraints for {pid} != lock c_sorted_restraints!",
        )
        w_restraints = canonicalize_and_sort_restraints(mw["w_restraints"], entity_lengths=ent_lens)
        _require(
            _restraint_canonical_tuples(w_restraints) == _restraint_canonical_tuples(mw["w_restraints"]),
            f"G_TOPO: lock w_restraints for {pid} not in canonical sorted order!",
        )
        canonical_restraints_by_pid[pid] = {
            "c_sorted_restraints": c_sorted_lock,
            "w_restraints": mw["w_restraints"],
        }

        eval_C = build_packet_restraint_evaluators(c_sorted_lock, topo, denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
        eval_W = build_packet_restraint_evaluators(mw["w_restraints"], topo, denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)

        for role in ALL_ROLES:
            ak = role if role in ("U", "B") else f"{pid}__{role}"
            x_t = raw_coords_dict[ak][:, :N_valid, :].detach().cpu().to(torch.float32)
            x_np32 = x_t.numpy()
            x_np64 = x_np32.astype(np.float64)
            with torch.no_grad():
                ev_ca = eval_C["pot_ca_c1"].evaluate(x_t)
                ev_rep = eval_C["pot_rep"].evaluate(x_t)
                ev_cA = eval_C["pot_copyA"].evaluate(x_t)
                ev_cB = eval_C["pot_copyB"].evaluate(x_t)
                ev_ws = eval_W["pot_ca_c1"].evaluate(x_t) if role in ("W_A", "W_B") else None

            stored_list = stage1_lock["l3_slots_raw"][role][pid]
            _require(len(stored_list) == S, f"Stored slot count mismatch for ({role}, {pid})")
            for s in range(S):
                st_row = stored_list[s]
                _require(int(st_row["sample_idx"]) == s, f"Slot sample_idx mismatch at ({role},{pid},{s})")
                k_r = int(eval_C["pot_ca_c1"].num_restraints)
                calc_ca_l = float(ev_ca["loss_per_sample"][s].item())
                calc_ca_s = int(k_r - int(ev_ca["n_active"][s].item()))
                calc_rep_l = float(ev_rep["loss_per_sample"][s].item())
                calc_rep_s = int(k_r - int(ev_rep["n_active"][s].item()))
                calc_cA_l = float(ev_cA["loss_per_sample"][s].item())
                calc_cB_l = float(ev_cB["loss_per_sample"][s].item())
                calc_hm_l, calc_hm_s = eval_heavy_atom_min_dist_huber_typed(x_np32[s], eval_C["heavy_specs"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)

                # Parallel true-FP64 Huber & sat calculation
                ca64_l, ca64_s = eval_copy_sym_huber_fp64(x_np64[s], eval_C["fp64_specs_ca"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                rep64_l, rep64_s = eval_copy_sym_huber_fp64(x_np64[s], eval_C["fp64_specs_rep"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                cA64_l, _ = eval_copy_sym_huber_fp64(x_np64[s], eval_C["fp64_specs_cA"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                cB64_l, _ = eval_copy_sym_huber_fp64(x_np64[s], eval_C["fp64_specs_cB"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                hm64_l, hm64_s = eval_heavy_atom_min_dist_huber_typed(x_np64[s], eval_C["heavy_specs"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                for l32, l64 in ((calc_ca_l, ca64_l), (calc_rep_l, rep64_l), (calc_cA_l, cA64_l), (calc_cB_l, cB64_l), (calc_hm_l, hm64_l)):
                    max_fp32_vs_fp64_huber_diff = max(max_fp32_vs_fp64_huber_diff, abs(l32 - l64))
                if (calc_ca_s != ca64_s) or (calc_rep_s != rep64_s) or (calc_hm_s != hm64_s):
                    fp32_vs_fp64_sat_flips.append({
                        "pid": pid, "role": role, "sample_idx": s,
                        "ca_s32_s64": [calc_ca_s, ca64_s], "rep_s32_s64": [calc_rep_s, rep64_s], "hm_s32_s64": [calc_hm_s, hm64_s],
                    })

                for cname, cval in (
                    ("loss_ca_c1_C", calc_ca_l),
                    ("loss_rep_C", calc_rep_l),
                    ("loss_heavy_min_C", calc_hm_l),
                    ("loss_copyA_only_C", calc_cA_l),
                    ("loss_copyB_only_C", calc_cB_l),
                ):
                    diff = abs(cval - float(st_row[cname]))
                    max_huber_diff = max(max_huber_diff, diff)
                    _require(diff <= 1e-5, f"G_REVERIFY_S1 Huber mismatch at ({role},{pid},s={s}) {cname}: calc={cval} vs stored={st_row[cname]} (diff={diff})")
                for iname, ival in (
                    ("sat_ca_c1_C", calc_ca_s),
                    ("sat_rep_C", calc_rep_s),
                    ("sat_heavy_min_C", calc_hm_s),
                ):
                    idiff = abs(ival - int(st_row[iname]))
                    max_int_diff = max(max_int_diff, idiff)
                    _require(idiff == 0, f"G_REVERIFY_S1 int mismatch at ({role},{pid},s={s}) {iname}: {ival} vs {st_row[iname]}")

                if role in ("W_A", "W_B"):
                    assert ev_ws is not None
                    calc_ws_l = float(ev_ws["loss_per_sample"][s].item())
                    calc_ws_s = int(int(eval_W["pot_ca_c1"].num_restraints) - int(ev_ws["n_active"][s].item()))
                    ws64_l, ws64_s = eval_copy_sym_huber_fp64(x_np64[s], eval_W["fp64_specs_ca"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                    max_fp32_vs_fp64_huber_diff = max(max_fp32_vs_fp64_huber_diff, abs(calc_ws_l - ws64_l))
                    if calc_ws_s != ws64_s:
                        fp32_vs_fp64_sat_flips.append({"pid": pid, "role": role, "sample_idx": s, "w_self_s32_s64": [calc_ws_s, ws64_s]})
                    wdiff = abs(calc_ws_l - float(st_row["loss_ca_c1_W_self"]))
                    max_huber_diff = max(max_huber_diff, wdiff)
                    _require(wdiff <= 1e-5, f"G_REVERIFY_S1 W_self loss mismatch at ({role},{pid},s={s}): {calc_ws_l} vs {st_row['loss_ca_c1_W_self']}")
                    widiff = abs(calc_ws_s - int(st_row["sat_ca_c1_W_self"]))
                    max_int_diff = max(max_int_diff, widiff)
                    _require(widiff == 0, f"G_REVERIFY_S1 W_self sat mismatch at ({role},{pid},s={s})")
                    n_w_self_checked += 1

                # Verify all geometry fields mapped onto this archived slot!
                sg = st_row["geom"]
                cg = geom_90[ak][s]
                for cid in ("0", "1", "2"):
                    rdiff = abs(cg["per_chain_bb_rmsd_vs_U"][cid] - float(sg["per_chain_bb_rmsd_vs_U"][cid]))
                    max_rmsd_diff = max(max_rmsd_diff, rdiff)
                    _require(rdiff <= 1e-12, f"G_REVERIFY_S1 chain {cid} RMSD mismatch at ({role},{pid},s={s}): diff={rdiff}")
                for gkey in ("mean_chain_bb_rmsd_vs_U", "global_valid_atom_rmsd_vs_U", "global_valid_atom_rmsd_vs_B"):
                    rdiff = abs(cg[gkey] - float(sg[gkey]))
                    max_rmsd_diff = max(max_rmsd_diff, rdiff)
                    _require(rdiff <= 1e-12, f"G_REVERIFY_S1 {gkey} mismatch at ({role},{pid},s={s}): diff={rdiff}")
                for ckey in ("sn_lt15_total", "sn_lt15_added_vs_U", "pr_lt15_total", "pr_lt15_added_vs_U"):
                    idiff = abs(int(cg[ckey]) - int(sg[ckey]))
                    max_int_diff = max(max_int_diff, idiff)
                    _require(idiff == 0, f"G_REVERIFY_S1 {ckey} mismatch at ({role},{pid},s={s}): {cg[ckey]} vs {sg[ckey]}")
                n_l3_slots_checked += 1

    _require(n_l3_slots_checked == 120, f"Expected exact 120 L3 slots verified, got {n_l3_slots_checked}")
    _require(n_w_self_checked == 40, f"Expected exact 40 W_self slots verified, got {n_w_self_checked}")
    _require(len(expected_arm_keys) * S == 90, f"Expected exact 90 geom arm slots, got {len(expected_arm_keys) * S}")

    arm_to_unique_group = {k: unique_group_by_sha[arm_sha_by_key[k]] for k in expected_arm_keys}
    return {
        "gate_reverify_s1_pass": True,
        "huber_params_verified": {"huber_delta_A": HUBER_DELTA_A, "d_upper_A": D_UPPER_A, "denom_k": DENOM_K},
        "n_formal_arms": len(expected_arm_keys),
        "n_unique_arm_coord_tensors": len(unique_group_members),
        "unique_group_members": unique_group_members,
        "arm_to_unique_group": arm_to_unique_group,
        "arm_coord_shas": arm_sha_by_key,
        "r2_tensor_byte_identical_to_first_run": True,
        "n_l3_slots_verified": n_l3_slots_checked,
        "n_w_self_slots_verified": n_w_self_checked,
        "n_geom_arm_slots_verified": len(expected_arm_keys) * S,
        "max_huber_abs_diff_A2": max_huber_diff,
        "max_fp32_vs_fp64_huber_diff_A2": max_fp32_vs_fp64_huber_diff,
        "fp32_vs_fp64_sat_flips": fp32_vs_fp64_sat_flips,
        "max_kabsch_rmsd_abs_diff_A": max_rmsd_diff,
        "max_int_count_abs_diff": max_int_diff,
        "fp32_vs_fp64_boundary_flips": fp32_vs_fp64_boundary_flips,
        "n_fp32_vs_fp64_boundary_flip_slots": len(fp32_vs_fp64_boundary_flips),
        "canonical_restraints_by_pid": canonical_restraints_by_pid,
        "geom_90_legacy_fp32": geom_90,
        "pr_sets_f32_by_arm": pr_sets_f32_by_arm,
        "pr_sets_f64_by_arm": pr_sets_f64_by_arm,
    }


# ---------------------------------------------------------------------------
# 5. Part B — Independent FP64 Intrinsic Physical Geometry (Families 1–6)
# ---------------------------------------------------------------------------

def _dihedral_deg_fp64(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Tuple[Optional[float], bool]:
    """Exact IUPAC right-handed dihedral angle in degrees wrapped to (-180.0, 180.0].
    Returns `(angle_deg, is_degenerate)`.
    """
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n0, n1, n2 = float(np.linalg.norm(b0)), float(np.linalg.norm(b1)), float(np.linalg.norm(b2))
    if n0 <= 1e-9 or n1 <= 1e-9 or n2 <= 1e-9:
        return None, True
    b1_hat = b1 / n1
    v = b0 - float(np.dot(b0, b1_hat)) * b1_hat
    w = b2 - float(np.dot(b2, b1_hat)) * b1_hat
    if float(np.linalg.norm(v)) <= 1e-9 or float(np.linalg.norm(w)) <= 1e-9:
        return None, True
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_hat, v), w))
    ang = float(math.degrees(math.atan2(y, x)))
    if ang <= -180.0:
        ang += 360.0
    elif ang > 180.0:
        ang -= 360.0
    return ang, False


def _in_custom_coarse_rama_boxes(phi_deg: float, psi_deg: float, res_class: str) -> bool:
    for (p0, p1, s0, s1) in CUSTOM_COARSE_RAMA_BOXES[res_class]:
        if p0 <= phi_deg <= p1 and s0 <= psi_deg <= s1:
            return True
    return False


def _precompute_fast_geom_index(topo: Mapping[str, Any]) -> Dict[str, Any]:
    """Precompute static NumPy index arrays from `runtime_topo` for fast FP64 evaluation."""
    N = int(topo["n_valid_atoms"])
    bonds = topo["covalent_bonds"]
    bond_ij = np.array([[b["i"], b["j"]] for b in bonds], dtype=np.int64).reshape(-1, 2)
    bond_d0 = np.array([b["d0_A"] for b in bonds], dtype=np.float64)
    bond_kind = [b["kind"] for b in bonds]

    angles = topo["covalent_angles_13"]
    ang_ijk = np.array([[a["end_a"], a["center"], a["end_b"]] for a in angles], dtype=np.int64).reshape(-1, 3)
    ang_th0 = np.array([a["theta0_deg"] for a in angles], dtype=np.float64)
    ang_kind = [a["kind"] for a in angles]

    # Exact 1-2 and 1-3 exclusion key set `a * N + b` (`a < b`)
    excl_12_13: Set[int] = set()
    for b in bonds:
        excl_12_13.add(int(b["i"]) * N + int(b["j"]))
    for a in angles:
        ea, eb = int(a["end_a"]), int(a["end_b"])
        excl_12_13.add(min(ea, eb) * N + max(ea, eb))

    # Precompute all valid local `|Δres| <= 1` non-1-2/non-1-3 atom pairs ONCE (exact!)
    res_atom_maps = topo["res_atom_maps"]
    res_atom_lists: Dict[Tuple[int, int], List[int]] = {
        k: sorted(v.values()) for k, v in res_atom_maps.items()
    }
    local_adj_pairs_list: List[Tuple[int, int]] = []
    for (aid, rid), alist in sorted(res_atom_lists.items()):
        # Same residue
        m = len(alist)
        for ii in range(m):
            ai = alist[ii]
            for jj in range(ii + 1, m):
                aj = alist[jj]
                if (ai * N + aj) not in excl_12_13:
                    local_adj_pairs_list.append((ai, aj))
        # Adjacent residue rid + 1 on same chain
        nxt_list = res_atom_lists.get((aid, rid + 1))
        if nxt_list is not None:
            for ai in alist:
                for aj in nxt_list:
                    lo, hi = (ai, aj) if ai < aj else (aj, ai)
                    if (lo * N + hi) not in excl_12_13:
                        local_adj_pairs_list.append((lo, hi))
    local_adj_pairs_np = np.array(local_adj_pairs_list, dtype=np.int64).reshape(-1, 2)

    # Flattened piercing ring triangles
    tri_atoms: List[List[int]] = []
    tri_ring_id: List[int] = []
    ring_poly_sets: Dict[int, Set[int]] = {}
    for r in topo["piercing_rings"]:
        rid = int(r["ring_id"])
        ring_poly_sets[rid] = set(int(x) for x in r["polygon_atoms"])
        for t in r["triangles"]:
            tri_atoms.append([int(t[0]), int(t[1]), int(t[2])])
            tri_ring_id.append(rid)
    tri_atoms_np = np.array(tri_atoms, dtype=np.int64).reshape(-1, 3)
    tri_ring_id_np = np.array(tri_ring_id, dtype=np.int64)

    # Peptide omega, phi, psi, RNA eta, theta, sequential backbone trace indices
    res_meta = topo["res_meta"]
    omega_specs: List[Dict[str, Any]] = []
    phi_specs: List[Dict[str, Any]] = []
    psi_specs: List[Dict[str, Any]] = []
    ca_trace_specs: List[Dict[str, Any]] = []
    rna_trace_specs: List[Dict[str, Any]] = []
    eta_specs: List[Dict[str, Any]] = []
    theta_specs: List[Dict[str, Any]] = []

    chain_res_sorted: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    for (aid, rid) in sorted(res_atom_maps.keys()):
        chain_res_sorted.setdefault(aid, []).append(rid)

    for aid, rids in sorted(chain_res_sorted.items()):
        for idx_pos, rid in enumerate(rids):
            am = res_atom_maps[(aid, rid)]
            rm = res_meta[(aid, rid)]
            if rm["mol_type"] == int(boltz_const.chain_type_ids["PROTEIN"]):
                if (aid, rid - 1) in res_atom_maps:
                    prev_am = res_atom_maps[(aid, rid - 1)]
                    phi_specs.append({
                        "asym_id": aid, "res_idx_0b": rid, "res_name": rm["res_name"],
                        "atoms": [prev_am["C"], am["N"], am["CA"], am["C"]],
                    })
                if (aid, rid + 1) in res_atom_maps:
                    nxt_am = res_atom_maps[(aid, rid + 1)]
                    nxt_rm = res_meta[(aid, rid + 1)]
                    psi_specs.append({
                        "asym_id": aid, "res_idx_0b": rid, "res_name": rm["res_name"],
                        "atoms": [am["N"], am["CA"], am["C"], nxt_am["N"]],
                    })
                    omega_specs.append({
                        "asym_id": aid, "res_idx_0b": rid, "next_res_name": nxt_rm["res_name"],
                        "is_pre_pro": bool(nxt_rm["res_name"] == "PRO"),
                        "atoms": [am["CA"], am["C"], nxt_am["N"], nxt_am["CA"]],
                    })
                    ca_trace_specs.append({
                        "asym_id": aid, "res_idx_0b": rid, "atoms": [am["CA"], nxt_am["CA"]],
                    })
            elif rm["mol_type"] == int(boltz_const.chain_type_ids["RNA"]):
                if (aid, rid + 1) in res_atom_maps:
                    nxt_am = res_atom_maps[(aid, rid + 1)]
                    rna_trace_specs.append({
                        "asym_id": aid, "res_idx_0b": rid,
                        "P": [am["P"], nxt_am["P"]],
                        "C4'": [am["C4'"], nxt_am["C4'"]],
                        "C1'": [am["C1'"], nxt_am["C1'"]],
                    })
                    # theta(r) = (P_r, C4'_r, P_{r+1}, C4'_{r+1}) for r in [0..L_rna-2]
                    theta_specs.append({
                        "asym_id": aid, "res_idx_0b": rid,
                        "atoms": [am["P"], am["C4'"], nxt_am["P"], nxt_am["C4'"]],
                    })
                    if (aid, rid - 1) in res_atom_maps:
                        prev_am = res_atom_maps[(aid, rid - 1)]
                        # eta(r) = (C4'_{r-1}, P_r, C4'_r, P_{r+1}) for r in [1..L_rna-2]
                        eta_specs.append({
                            "asym_id": aid, "res_idx_0b": rid,
                            "atoms": [prev_am["C4'"], am["P"], am["C4'"], nxt_am["P"]],
                        })

    # RNA base core atoms per nucleotide (ordered by res_idx_0b)
    rna_bases_ordered: List[Dict[str, Any]] = []
    for pr in topo["planar_rings"]:
        if pr["group_kind"] == "rna_base_core":
            rna_bases_ordered.append(pr)
    rna_bases_ordered.sort(key=lambda r: (r["asym_id"], r["res_idx_0b"]))

    # Per-chain heavy atom indices
    chain_heavy_atoms: Dict[int, np.ndarray] = {}
    for cid in (0, 1, 2):
        chain_heavy_atoms[cid] = np.where(topo["atom_asym_np"] == cid)[0].astype(np.int64)

    return {
        "bond_ij": bond_ij,
        "bond_d0": bond_d0,
        "bond_kind": bond_kind,
        "ang_ijk": ang_ijk,
        "ang_th0": ang_th0,
        "ang_kind": ang_kind,
        "excl_12_13": excl_12_13,
        "local_adj_pairs_np": local_adj_pairs_np,
        "tri_atoms_np": tri_atoms_np,
        "tri_ring_id_np": tri_ring_id_np,
        "ring_poly_sets": ring_poly_sets,
        "omega_specs": omega_specs,
        "phi_specs": phi_specs,
        "psi_specs": psi_specs,
        "ca_trace_specs": ca_trace_specs,
        "rna_trace_specs": rna_trace_specs,
        "eta_specs": eta_specs,
        "theta_specs": theta_specs,
        "rna_bases_ordered": rna_bases_ordered,
        "chain_heavy_atoms": chain_heavy_atoms,
    }


def _find_exact_ring_piercings_fp64(
    xyz: np.ndarray,
    topo: Mapping[str, Any],
    gidx: Mapping[str, Any],
) -> Dict[str, Any]:
    """Exact Family 4 Möller-Trumbore ring-piercing detector (§136.2.4):
    - Excludes edges sharing >=1 atom with ring polygon.
    - Degenerate triangle (`||n|| <= 1e-9`) counted in `degenerate_ring_tri_count`.
    - Coplanar (`|n.(end-start)| <= 1e-9`) skipped.
    - Strict interior `t in (1e-7, 1 - 1e-7)`, inclusive barycentric `>= -1e-12 * ||n||^2`.
    - Deduplicated strictly by `(min(a,b), max(a,b), ring_id)` so center hexagon diagonal = 1!
    """
    seg = gidx["bond_ij"]
    tri = gidx["tri_atoms_np"]
    tri_rid = gidx["tri_ring_id_np"]
    rings = topo["piercing_rings"]
    poly_sets = gidx["ring_poly_sets"]
    asym_a = topo["atom_asym_np"]
    res_a = topo["atom_res_np"]
    is_p = topo["atom_is_p_np"]
    is_r = topo["atom_is_r_np"]
    anames = topo["atom_names"]
    rnames = topo["atom_res_name"]

    if len(seg) == 0 or len(tri) == 0:
        return {
            "primary_total": 0, "primary_by_type": {"prot-prot_intra": 0, "prot-prot_inter": 0, "rna-rna_intra": 0, "prot-rna": 0},
            "aux_same_chain_adj_zero_shared": 0, "aux_same_residue_zero_shared": 0,
            "degenerate_ring_tri_count": 0, "crossings_primary": [], "crossings_auxiliary": [],
        }

    # Check degenerate ring triangles first (record exact ring & atom locations!)
    B_all = xyz[tri]
    n_all = np.cross(B_all[:, 1] - B_all[:, 0], B_all[:, 2] - B_all[:, 0])
    n_norm2_all = np.sum(n_all * n_all, axis=-1)
    n_norm_all = np.sqrt(n_norm2_all)
    valid_tri_mask = n_norm_all > 1e-9
    deg_tri_count = int((~valid_tri_mask).sum())
    deg_tri_items: List[Dict[str, Any]] = []
    if deg_tri_count > 0:
        for bad_idx in np.where(~valid_tri_mask)[0].tolist():
            rid_b = int(tri_rid[bad_idx])
            r_obj = rings[rid_b]
            deg_tri_items.append({
                "kind": "degenerate_ring_triangle",
                "atoms": [int(x) for x in tri[bad_idx].tolist()],
                "desc": f"ring_{rid_b}:{r_obj['ring_kind']}:c{r_obj['asym_id']}:{r_obj['res_name']}{r_obj['res_idx_0b']}",
                "value": float(n_norm_all[bad_idx]),
            })

    if not bool(valid_tri_mask.any()):
        return {
            "primary_total": 0, "primary_by_type": {"prot-prot_intra": 0, "prot-prot_inter": 0, "rna-rna_intra": 0, "prot-rna": 0},
            "aux_same_chain_adj_zero_shared": 0, "aux_same_residue_zero_shared": 0,
            "degenerate_ring_tri_count": deg_tri_count, "degenerate_ring_tri_items": deg_tri_items,
            "crossings_primary": [], "crossings_auxiliary": [],
        }

    tri_v = tri[valid_tri_mask]
    tri_rid_v = tri_rid[valid_tri_mask]
    B_v = B_all[valid_tri_mask]
    n_v = n_all[valid_tri_mask]
    n_norm2_v = n_norm2_all[valid_tri_mask]

    A = xyz[seg]
    mid = A.mean(axis=1)
    cen = B_v.mean(axis=1)
    ra = np.linalg.norm(A - mid[:, None, :], axis=2).max(axis=1)
    rb = np.linalg.norm(B_v - cen[:, None, :], axis=2).max(axis=1)
    max_rad = float(ra.max() + rb.max() + 1e-6)
    coo = cKDTree(mid).sparse_distance_matrix(cKDTree(cen), max_rad, output_type="coo_matrix")

    primary_hits: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    aux_hits: Dict[Tuple[int, int, int], Dict[str, Any]] = {}

    if coo.nnz > 0:
        ok = coo.data <= (ra[coo.row] + rb[coo.col] + 1e-6)
        cand_i = coo.row[ok]
        cand_j = coo.col[ok]
        for si, tj in zip(cand_i.tolist(), cand_j.tolist()):
            a_i, b_i = int(seg[si, 0]), int(seg[si, 1])
            rid = int(tri_rid_v[tj])
            pset = poly_sets[rid]
            if a_i in pset or b_i in pset:
                continue  # Exclude any covalent edge sharing >=1 atom with ring polygon
            start, end = xyz[a_i], xyz[b_i]
            v, w, t_pt = B_v[tj, 0], B_v[tj, 1], B_v[tj, 2]
            nv = n_v[tj]
            nn2 = float(n_norm2_v[tj])
            den = float(np.dot(nv, end - start))
            if abs(den) <= 1e-9:
                continue  # Coplanar
            t_hit = float(np.dot(nv, v - start) / den)
            if not (1e-7 < t_hit < 1.0 - 1e-7):
                continue
            pt = start + t_hit * (end - start)
            eps_b = -1e-12 * nn2
            if (
                float(np.dot(nv, np.cross(w - v, pt - v))) >= eps_b
                and float(np.dot(nv, np.cross(t_pt - w, pt - w))) >= eps_b
                and float(np.dot(nv, np.cross(v - t_pt, pt - t_pt))) >= eps_b
            ):
                key = (min(a_i, b_i), max(a_i, b_i), rid)
                r_obj = rings[rid]
                r_asym = int(r_obj["asym_id"])
                r_res = int(r_obj["res_idx_0b"])
                same_chain_seps = [abs(int(res_a[e]) - r_res) for e in (a_i, b_i) if int(asym_a[e]) == r_asym]
                if not same_chain_seps:
                    sep_class = "cross_chain"
                    is_primary = True
                else:
                    min_sep = min(same_chain_seps)
                    if min_sep > 1:
                        sep_class = "same_chain_nonadj"
                        is_primary = True
                    elif min_sep == 1:
                        sep_class = "same_chain_adj_zero_shared"
                        is_primary = False
                    else:
                        sep_class = "same_residue_zero_shared"
                        is_primary = False

                seg_is_r = bool(is_r[a_i] or is_r[b_i])
                seg_is_p = bool(is_p[a_i] or is_p[b_i])
                ring_is_r = r_obj["mol_kind"] == "RNA"
                if (seg_is_p and ring_is_r) or (seg_is_r and not ring_is_r):
                    pair_type = "prot-rna"
                elif seg_is_r and ring_is_r:
                    pair_type = "rna-rna_intra"
                else:
                    pair_type = "prot-prot_inter" if sep_class == "cross_chain" else "prot-prot_intra"

                rec = {
                    "seg_atoms": [key[0], key[1]],
                    "seg_desc": f"c{asym_a[a_i]}:{rnames[a_i]}{res_a[a_i]}.{anames[a_i]}-c{asym_a[b_i]}:{rnames[b_i]}{res_a[b_i]}.{anames[b_i]}",
                    "ring_id": rid,
                    "ring_kind": r_obj["ring_kind"],
                    "ring_desc": f"c{r_asym}:{r_obj['res_name']}{r_res}",
                    "sep_class": sep_class,
                    "pair_type": pair_type,
                    "t_hit": float(t_hit),
                }
                if is_primary:
                    if key not in primary_hits:
                        primary_hits[key] = rec
                else:
                    if key not in aux_hits:
                        aux_hits[key] = rec

    prim_list = [primary_hits[k] for k in sorted(primary_hits.keys())]
    aux_list = [aux_hits[k] for k in sorted(aux_hits.keys())]
    prim_by_type = {"prot-prot_intra": 0, "prot-prot_inter": 0, "rna-rna_intra": 0, "prot-rna": 0}
    for rec in prim_list:
        prim_by_type[rec["pair_type"]] += 1

    return {
        "primary_total": len(prim_list),
        "primary_by_type": prim_by_type,
        "aux_same_chain_adj_zero_shared": sum(1 for r in aux_list if r["sep_class"] == "same_chain_adj_zero_shared"),
        "aux_same_residue_zero_shared": sum(1 for r in aux_list if r["sep_class"] == "same_residue_zero_shared"),
        "degenerate_ring_tri_count": deg_tri_count,
        "degenerate_ring_tri_items": deg_tri_items,
        "crossings_primary": prim_list,
        "crossings_auxiliary": aux_list,
    }


def _compute_steric_spectrum_fp64(
    xyz: np.ndarray,
    topo: Mapping[str, Any],
    gidx: Mapping[str, Any],
) -> Dict[str, Any]:
    """Exact Family 5 5-class non-1-2/non-1-3 FP64 steric overlap spectrum with:
    - True global `d_min_A` (NEVER capped at 2.2 A, adaptive expanding-radius search for BOTH raw & disulfide-exempt!).
    - Full closed-interval `[1.75, 2.25]` disulfide counting (`n_disulfide_in_closed_1p75_2p25`, capturing
      2.20, 2.23, 2.25 A!) reported cleanly alongside `n_disulfide_exempted_lt_2p2`.
    """
    is_p = topo["atom_is_p_np"]
    is_r = topo["atom_is_r_np"]
    asym_a = topo["atom_asym_np"]
    res_a = topo["atom_res_np"]
    anames = topo["atom_names"]
    rnames = topo["atom_res_name"]

    def _is_cys_sg_disulfide(a: int, b: int, d: float) -> bool:
        return bool(
            anames[a] == "SG" and anames[b] == "SG"
            and rnames[a] == "CYS" and rnames[b] == "CYS"
            and (1.75 - 1e-12 <= d <= 2.25 + 1e-12)
        )

    def _empty_spec(*, with_disulfide: bool = False) -> Dict[str, Any]:
        base = {
            "lt_1p2": 0, "lt_1p5": 0, "lt_2p0": 0, "lt_2p2": 0,
            "d_min_A": None, "d_min_defined": False, "d_min_reason": "empty_pair_class",
        }
        if with_disulfide:
            return {
                "raw": dict(base),
                "disulfide_exempt": dict(base),
                "n_disulfide_in_closed_1p75_2p25": 0,
                "n_disulfide_exempted_lt_2p2": 0,
            }
        return base

    def _exact_nonlocal_same_chain(
        idx_arr: np.ndarray,
        *,
        check_disulfide: bool = False,
    ) -> Tuple[np.ndarray, Optional[float], np.ndarray, int, Optional[float], List[Tuple[int, int, float]]]:
        """Return `(dists_lt22, dmin_raw, ds_mask_lt22, n_ds_closed_175_225, dmin_ex, pairs_lt15)`."""
        if len(idx_arr) < 2:
            return np.zeros((0,), np.float64), None, np.zeros((0,), bool), 0, None, []
        sub_xyz = xyz[idx_arr]
        sub_res = res_a[idx_arr]
        if int(sub_res.max()) - int(sub_res.min()) <= 1:
            return np.zeros((0,), np.float64), None, np.zeros((0,), bool), 0, None, []
        tree = cKDTree(sub_xyz)
        max_span = float(np.linalg.norm(sub_xyz.max(axis=0) - sub_xyz.min(axis=0))) + 1.0

        # Step 1: exact query up to 2.25 + 1e-6 for ALL thresholds (<1.2, <1.5, <2.0, <2.2) AND closed [1.75, 2.25] disulfides!
        p225 = tree.query_pairs(2.25 + 1e-6, output_type="ndarray")
        dists_22 = np.zeros((0,), np.float64)
        ds_mask_22 = np.zeros((0,), bool)
        n_ds_closed = 0
        pairs_lt15: List[Tuple[int, int, float]] = []
        if len(p225) > 0:
            li, lj = p225.T
            nl = np.abs(sub_res[li] - sub_res[lj]) > 1
            if bool(nl.any()):
                li, lj = li[nl], lj[nl]
                dd = np.linalg.norm(sub_xyz[li] - sub_xyz[lj], axis=-1)
                gi, gj = idx_arr[li], idx_arr[lj]
                if check_disulfide:
                    ds_all = np.array([_is_cys_sg_disulfide(a, b, d) for a, b, d in zip(gi.tolist(), gj.tolist(), dd.tolist())], dtype=bool)
                    n_ds_closed = int(ds_all.sum())
                else:
                    ds_all = np.zeros((len(dd),), dtype=bool)
                m22 = dd < 2.2
                dists_22 = dd[m22]
                ds_mask_22 = ds_all[m22]
                m15 = dd < 1.5
                for a, b, d in zip(gi[m15].tolist(), gj[m15].tolist(), dd[m15].tolist()):
                    pairs_lt15.append((min(a, b), max(a, b), float(d)))

        # Step 2: adaptive expanding-radius exact global `dmin_raw` & `dmin_ex` (NEVER capped, NEVER fixed k!)
        rad = 4.0
        dmin_raw: Optional[float] = None
        dmin_ex: Optional[float] = None
        while True:
            cur_r = min(rad, max_span)
            pairs = tree.query_pairs(cur_r, output_type="ndarray")
            if len(pairs) > 0:
                li, lj = pairs.T
                nl = np.abs(sub_res[li] - sub_res[lj]) > 1
                if bool(nl.any()):
                    li, lj = li[nl], lj[nl]
                    dd = np.linalg.norm(sub_xyz[li] - sub_xyz[lj], axis=-1)
                    if dmin_raw is None:
                        dmin_raw = float(dd.min())
                    if not check_disulfide:
                        dmin_ex = dmin_raw
                        break
                    gi, gj = idx_arr[li], idx_arr[lj]
                    non_ds = np.array([not _is_cys_sg_disulfide(a, b, d) for a, b, d in zip(gi.tolist(), gj.tolist(), dd.tolist())], dtype=bool)
                    if bool(non_ds.any()):
                        dmin_ex = float(dd[non_ds].min())
                        break
            if cur_r >= max_span:
                break
            rad *= 2.0
        return dists_22, dmin_raw, ds_mask_22, n_ds_closed, dmin_ex, pairs_lt15

    # 1. PR (Protein-RNA cross-type)
    p_idx = np.where(is_p)[0]
    r_idx = np.where(is_r)[0]
    pr_lt15_pairs: List[Tuple[int, int, float]] = []
    if len(p_idx) > 0 and len(r_idx) > 0:
        tp, tr = cKDTree(xyz[p_idx]), cKDTree(xyz[r_idx])
        nn_dists, _ = tp.query(xyz[r_idx], k=1)
        pr_dmin = float(np.min(nn_dists))
        nbrs = tp.query_ball_tree(tr, r=2.2 + 1e-6)
        pr_d22_l: List[float] = []
        for kp, rlst in enumerate(nbrs):
            if not rlst:
                continue
            pa = int(p_idx[kp])
            px = xyz[pa]
            for mr in rlst:
                ra = int(r_idx[mr])
                d = float(np.linalg.norm(px - xyz[ra]))
                if d < 2.2:
                    pr_d22_l.append(d)
                    if d < 1.5:
                        pr_lt15_pairs.append((min(pa, ra), max(pa, ra), d))
        pr_d22 = np.array(pr_d22_l, dtype=np.float64)
        pr_spec = {
            "lt_1p2": int((pr_d22 < 1.2).sum()), "lt_1p5": int((pr_d22 < 1.5).sum()),
            "lt_2p0": int((pr_d22 < 2.0).sum()), "lt_2p2": int((pr_d22 < 2.2).sum()),
            "d_min_A": pr_dmin, "d_min_defined": True, "d_min_reason": None,
        }
    else:
        pr_spec = _empty_spec(with_disulfide=False)

    # 2. PP_intra_nonlocal (chains 0 and 1 separately)
    p0_idx = np.where(is_p & (asym_a == 0))[0]
    p1_idx = np.where(is_p & (asym_a == 1))[0]
    d22_0, dmin0, ds0, nds0, dmin_ex0, p15_0 = _exact_nonlocal_same_chain(p0_idx, check_disulfide=True)
    d22_1, dmin1, ds1, nds1, dmin_ex1, p15_1 = _exact_nonlocal_same_chain(p1_idx, check_disulfide=True)
    pp_intra_d22 = np.concatenate([d22_0, d22_1])
    pp_intra_ds = np.concatenate([ds0, ds1])
    dmins_raw = [x for x in (dmin0, dmin1) if x is not None]
    dmins_ex = [x for x in (dmin_ex0, dmin_ex1) if x is not None]
    pp_intra_lt15_pairs = p15_0 + p15_1
    if dmins_raw:
        raw_i = {
            "lt_1p2": int((pp_intra_d22 < 1.2).sum()), "lt_1p5": int((pp_intra_d22 < 1.5).sum()),
            "lt_2p0": int((pp_intra_d22 < 2.0).sum()), "lt_2p2": int((pp_intra_d22 < 2.2).sum()),
            "d_min_A": float(min(dmins_raw)), "d_min_defined": True, "d_min_reason": None,
        }
        d_ex_arr = pp_intra_d22[~pp_intra_ds]
        ex_i = {
            "lt_1p2": int((d_ex_arr < 1.2).sum()), "lt_1p5": int((d_ex_arr < 1.5).sum()),
            "lt_2p0": int((d_ex_arr < 2.0).sum()), "lt_2p2": int((d_ex_arr < 2.2).sum()),
            "d_min_A": float(min(dmins_ex)) if dmins_ex else None,
            "d_min_defined": bool(dmins_ex),
            "d_min_reason": None if dmins_ex else "all_pairs_disulfide_exempted",
        }
        pp_intra_spec = {
            "raw": raw_i,
            "disulfide_exempt": ex_i,
            "n_disulfide_in_closed_1p75_2p25": int(nds0 + nds1),
            "n_disulfide_exempted_lt_2p2": int(pp_intra_ds.sum()),
        }
    else:
        pp_intra_spec = _empty_spec(with_disulfide=True)

    # 3. PP_inter (homodimer chain 0 vs chain 1 — full [1.75, 2.25] + adaptive expanding-radius dmin_ex!)
    pp_inter_lt15_pairs: List[Tuple[int, int, float]] = []
    if len(p0_idx) > 0 and len(p1_idx) > 0:
        x0_all, x1_all = xyz[p0_idx], xyz[p1_idx]
        tp0, tp1 = cKDTree(x0_all), cKDTree(x1_all)
        nn_d, _ = tp0.query(x1_all, k=1)
        dmin_inter_raw = float(np.min(nn_d))

        # Full closed-interval [1.75, 2.25] + <2.2 scan
        nbrs_225 = tp0.query_ball_tree(tp1, r=2.25 + 1e-6)
        inter_d22_l: List[float] = []
        inter_ds22_l: List[bool] = []
        n_inter_ds_closed = 0
        for k0, lst1 in enumerate(nbrs_225):
            if not lst1:
                continue
            a0 = int(p0_idx[k0])
            x0 = xyz[a0]
            for m1 in lst1:
                a1 = int(p1_idx[m1])
                d = float(np.linalg.norm(x0 - xyz[a1]))
                is_ds = _is_cys_sg_disulfide(a0, a1, d)
                if is_ds:
                    n_inter_ds_closed += 1
                if d < 2.2:
                    inter_d22_l.append(d)
                    inter_ds22_l.append(is_ds)
                    if d < 1.5:
                        pp_inter_lt15_pairs.append((min(a0, a1), max(a0, a1), d))
        inter_d22 = np.array(inter_d22_l, dtype=np.float64)
        inter_ds22 = np.array(inter_ds22_l, dtype=bool)

        # Adaptive expanding-radius exact `dmin_inter_ex` (NEVER fixed k=4!)
        dmin_inter_ex: Optional[float] = None
        if not (1.75 - 1e-12 <= dmin_inter_raw <= 2.25 + 1e-12):
            dmin_inter_ex = dmin_inter_raw
        else:
            both_pts = np.vstack([x0_all, x1_all])
            max_span_inter = float(np.linalg.norm(both_pts.max(axis=0) - both_pts.min(axis=0))) + 1.0
            rad_i = 4.0
            while True:
                cur_r = min(rad_i, max_span_inter)
                nbrs_r = tp0.query_ball_tree(tp1, r=cur_r)
                best_ex = float("inf")
                for k0, lst1 in enumerate(nbrs_r):
                    if not lst1:
                        continue
                    a0 = int(p0_idx[k0])
                    x0 = xyz[a0]
                    for m1 in lst1:
                        a1 = int(p1_idx[m1])
                        d = float(np.linalg.norm(x0 - xyz[a1]))
                        if not _is_cys_sg_disulfide(a0, a1, d):
                            if d < best_ex:
                                best_ex = d
                if math.isfinite(best_ex):
                    dmin_inter_ex = float(best_ex)
                    break
                if cur_r >= max_span_inter:
                    break
                rad_i *= 2.0

        raw_inter = {
            "lt_1p2": int((inter_d22 < 1.2).sum()), "lt_1p5": int((inter_d22 < 1.5).sum()),
            "lt_2p0": int((inter_d22 < 2.0).sum()), "lt_2p2": int((inter_d22 < 2.2).sum()),
            "d_min_A": dmin_inter_raw, "d_min_defined": True, "d_min_reason": None,
        }
        d_ex_inter = inter_d22[~inter_ds22]
        ex_inter = {
            "lt_1p2": int((d_ex_inter < 1.2).sum()), "lt_1p5": int((d_ex_inter < 1.5).sum()),
            "lt_2p0": int((d_ex_inter < 2.0).sum()), "lt_2p2": int((d_ex_inter < 2.2).sum()),
            "d_min_A": dmin_inter_ex, "d_min_defined": dmin_inter_ex is not None,
            "d_min_reason": None if dmin_inter_ex is not None else "all_pairs_disulfide_exempted",
        }
        pp_inter_spec = {
            "raw": raw_inter,
            "disulfide_exempt": ex_inter,
            "n_disulfide_in_closed_1p75_2p25": int(n_inter_ds_closed),
            "n_disulfide_exempted_lt_2p2": int(inter_ds22.sum()),
        }
    else:
        pp_inter_spec = _empty_spec(with_disulfide=True)

    # 4. RR_intra_nonlocal (RNA chain 2)
    rr_d22, rr_dmin, _, _, _, rr_lt15_pairs = _exact_nonlocal_same_chain(r_idx, check_disulfide=False)
    if rr_dmin is not None:
        rr_intra_spec = {
            "lt_1p2": int((rr_d22 < 1.2).sum()), "lt_1p5": int((rr_d22 < 1.5).sum()),
            "lt_2p0": int((rr_d22 < 2.0).sum()), "lt_2p2": int((rr_d22 < 2.2).sum()),
            "d_min_A": rr_dmin, "d_min_defined": True, "d_min_reason": None,
        }
    else:
        rr_intra_spec = _empty_spec(with_disulfide=False)

    # 5. local_adj_non1213 (exact precomputed |Δres|<=1 excluding 1-2 & 1-3)
    lap = gidx["local_adj_pairs_np"]
    local_lt15_pairs: List[Tuple[int, int, float]] = []
    if len(lap) > 0:
        ld = np.linalg.norm(xyz[lap[:, 0]] - xyz[lap[:, 1]], axis=-1)
        l_dmin = float(ld.min())
        m22 = ld < 2.2
        m15 = ld < 1.5
        for a, b, d in zip(lap[m15, 0].tolist(), lap[m15, 1].tolist(), ld[m15].tolist()):
            local_lt15_pairs.append((int(a), int(b), float(d)))
        ld22 = ld[m22]
        local_spec = {
            "lt_1p2": int((ld22 < 1.2).sum()), "lt_1p5": int((ld22 < 1.5).sum()),
            "lt_2p0": int((ld22 < 2.0).sum()), "lt_2p2": int((ld22 < 2.2).sum()),
            "d_min_A": l_dmin, "d_min_defined": True, "d_min_reason": None,
        }
    else:
        local_spec = _empty_spec(with_disulfide=False)

    all_lt12_details: List[Dict[str, Any]] = []
    all_lt15_details: List[Dict[str, Any]] = []
    for cls_name, plist in (
        ("PR", pr_lt15_pairs),
        ("PP_intra_nonlocal", pp_intra_lt15_pairs),
        ("PP_inter", pp_inter_lt15_pairs),
        ("RR_intra_nonlocal", rr_lt15_pairs),
        ("local_adj_non1213", local_lt15_pairs),
    ):
        for a, b, d in sorted(plist):
            item = {
                "pair_class": cls_name,
                "atoms": [a, b],
                "desc": f"c{asym_a[a]}:{rnames[a]}{res_a[a]}.{anames[a]}-c{asym_a[b]}:{rnames[b]}{res_a[b]}.{anames[b]}",
                "dist_A": float(d),
            }
            all_lt15_details.append(item)
            if d < 1.2:
                all_lt12_details.append(item)

    return {
        "PR": pr_spec,
        "PP_intra_nonlocal": pp_intra_spec,
        "PP_inter": pp_inter_spec,
        "RR_intra_nonlocal": rr_intra_spec,
        "local_adj_non1213": local_spec,
        "total_non1213_lt_1p2_raw": int(
            pr_spec["lt_1p2"] + pp_intra_spec["raw"]["lt_1p2"] + pp_inter_spec["raw"]["lt_1p2"]
            + rr_intra_spec["lt_1p2"] + local_spec["lt_1p2"]
        ),
        "total_non1213_lt_1p5_raw": int(
            pr_spec["lt_1p5"] + pp_intra_spec["raw"]["lt_1p5"] + pp_inter_spec["raw"]["lt_1p5"]
            + rr_intra_spec["lt_1p5"] + local_spec["lt_1p5"]
        ),
        "lt_1p2_details": all_lt12_details,
        "lt_1p5_details": all_lt15_details,
    }


def eval_single_structure_intrinsic_geom_fp64(
    xyz_valid_fp64: np.ndarray,
    topo: Mapping[str, Any],
    gidx: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute ALL single-structure FP64 intrinsic metrics (Families 1–5 + Family 6B + 3-cat undeterminables)."""
    xyz = np.asarray(xyz_valid_fp64, dtype=np.float64)
    _require(xyz.shape == (int(topo["n_valid_atoms"]), 3), f"Bad valid coords shape: {xyz.shape}")
    _require(bool(np.isfinite(xyz).all()), "Non-finite coordinate in intrinsic geometry evaluation!")

    anames = topo["atom_names"]
    rnames = topo["atom_res_name"]
    asym_a = topo["atom_asym_np"]
    res_a = topo["atom_res_np"]

    coord_degeneracies: Dict[str, int] = {
        "zero_len_bond_in_angle": 0,
        "collinear_bond_angle": 0,
        "degenerate_planar_ring": 0,
        "degenerate_omega_dihedral": 0,
        "degenerate_phi_dihedral": 0,
        "degenerate_psi_dihedral": 0,
        "degenerate_eta_dihedral": 0,
        "degenerate_theta_dihedral": 0,
        "degenerate_ring_triangle": 0,
        "degenerate_base_plane_normal": 0,
    }
    coord_degeneracy_items: List[Dict[str, Any]] = []

    # --- Family 1: Bonds, 1-3 Angles, Backbone Continuity ---
    bij = gidx["bond_ij"]
    bd0 = gidx["bond_d0"]
    bkind = gidx["bond_kind"]
    bdists = np.linalg.norm(xyz[bij[:, 0]] - xyz[bij[:, 1]], axis=-1) if len(bij) else np.zeros((0,), np.float64)
    berrs = np.abs(bdists - bd0)

    bond_stats_by_class: Dict[str, Any] = {}
    bond_gt015_items: List[Dict[str, Any]] = []
    bond_gt030_items: List[Dict[str, Any]] = []
    chain_break_items: List[Dict[str, Any]] = []
    for cls in ("intra_prot", "intra_rna", "peptide_CN", "rna_O3P"):
        idxs = [k for k, bk in enumerate(bkind) if bk == cls]
        if not idxs:
            bond_stats_by_class[cls] = {"n": 0, "rmsd_A": None, "max_abs_err_A": None, "gt_0p15": 0, "gt_0p30": 0}
            continue
        e_sub = berrs[idxs]
        d_sub = bdists[idxs]
        bond_stats_by_class[cls] = {
            "n": len(idxs),
            "rmsd_A": float(np.sqrt(np.mean(e_sub * e_sub))),
            "max_abs_err_A": float(np.max(e_sub)),
            "gt_0p15": int((e_sub > 0.15).sum()),
            "gt_0p30": int((e_sub > 0.30).sum()),
        }
        for k_pos, gi_b in enumerate(idxs):
            err_v = float(e_sub[k_pos])
            dist_v = float(d_sub[k_pos])
            a_i, b_i = int(bij[gi_b, 0]), int(bij[gi_b, 1])
            if err_v > 0.15:
                it = {
                    "kind": cls, "atoms": [a_i, b_i],
                    "desc": f"c{asym_a[a_i]}:{rnames[a_i]}{res_a[a_i]}.{anames[a_i]}-c{asym_a[b_i]}:{rnames[b_i]}{res_a[b_i]}.{anames[b_i]}",
                    "dist_A": dist_v, "ideal_A": float(bd0[gi_b]), "abs_err_A": err_v,
                }
                bond_gt015_items.append(it)
                if err_v > 0.30:
                    bond_gt030_items.append(it)
            if cls == "peptide_CN" and (dist_v > 1.80 or dist_v < 1.00):
                chain_break_items.append({
                    "kind": "peptide_CN_break", "atoms": [a_i, b_i],
                    "desc": f"c{asym_a[a_i]}:{rnames[a_i]}{res_a[a_i]}.C-c{asym_a[b_i]}:{rnames[b_i]}{res_a[b_i]}.N",
                    "dist_A": dist_v, "threshold": "d > 1.80 or d < 1.00",
                })
            elif cls == "rna_O3P" and (dist_v > 2.10 or dist_v < 1.20):
                chain_break_items.append({
                    "kind": "rna_O3P_break", "atoms": [a_i, b_i],
                    "desc": f"c{asym_a[a_i]}:{rnames[a_i]}{res_a[a_i]}.O3'-c{asym_a[b_i]}:{rnames[b_i]}{res_a[b_i]}.P",
                    "dist_A": dist_v, "threshold": "d > 2.10 or d < 1.20",
                })

    # Sequential backbone traces (auxiliary)
    ca_d = np.array([float(np.linalg.norm(xyz[s["atoms"][0]] - xyz[s["atoms"][1]])) for s in gidx["ca_trace_specs"]], dtype=np.float64)
    ca_trace = {
        "n": len(ca_d),
        "min_A": float(ca_d.min()) if len(ca_d) else None,
        "median_A": float(np.median(ca_d)) if len(ca_d) else None,
        "max_A": float(ca_d.max()) if len(ca_d) else None,
        "gt_4p5_count": int((ca_d > 4.50).sum()),
        "lt_2p5_count": int((ca_d < 2.50).sum()),
        "cis_like_lt_3p1_count": int((ca_d < 3.10).sum()),
    }
    rna_traces: Dict[str, Any] = {}
    for tk in ("P", "C4'", "C1'"):
        rd = np.array([float(np.linalg.norm(xyz[s[tk][0]] - xyz[s[tk][1]])) for s in gidx["rna_trace_specs"]], dtype=np.float64)
        rna_traces[tk] = {
            "n": len(rd),
            "min_A": float(rd.min()) if len(rd) else None,
            "median_A": float(np.median(rd)) if len(rd) else None,
            "max_A": float(rd.max()) if len(rd) else None,
            "gt_8p0_count": int((rd > 8.0).sum()),
            "lt_3p5_count": int((rd < 3.5).sum()),
        }

    # Complete 1-3 bond angles (detecting BOTH zero-length AND nonzero collinear degeneracies!)
    aijk = gidx["ang_ijk"]
    ath0 = gidx["ang_th0"]
    akind = gidx["ang_kind"]
    v1 = xyz[aijk[:, 0]] - xyz[aijk[:, 1]] if len(aijk) else np.zeros((0, 3), np.float64)
    v2 = xyz[aijk[:, 2]] - xyz[aijk[:, 1]] if len(aijk) else np.zeros((0, 3), np.float64)
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    nonzero_len = (n1 > 1e-9) & (n2 > 1e-9)
    sin_a = np.where(nonzero_len, np.linalg.norm(np.cross(v1, v2), axis=-1) / np.where(nonzero_len, n1 * n2, 1.0), 0.0)
    collinear_deg = nonzero_len & (sin_a <= 1e-7)
    ang_valid = nonzero_len & (~collinear_deg)
    coord_degeneracies["zero_len_bond_in_angle"] = int((~nonzero_len).sum())
    coord_degeneracies["collinear_bond_angle"] = int(collinear_deg.sum())
    for bad_i in np.where(~nonzero_len)[0].tolist():
        ea, cen, eb = int(aijk[bad_i, 0]), int(aijk[bad_i, 1]), int(aijk[bad_i, 2])
        coord_degeneracy_items.append({
            "kind": "zero_len_bond_in_angle", "atoms": [ea, cen, eb],
            "desc": f"{rnames[ea]}{res_a[ea]}.{anames[ea]}-{rnames[cen]}{res_a[cen]}.{anames[cen]}-{rnames[eb]}{res_a[eb]}.{anames[eb]}",
            "value": float(min(n1[bad_i], n2[bad_i])),
        })
    for bad_i in np.where(collinear_deg)[0].tolist():
        ea, cen, eb = int(aijk[bad_i, 0]), int(aijk[bad_i, 1]), int(aijk[bad_i, 2])
        coord_degeneracy_items.append({
            "kind": "collinear_bond_angle", "atoms": [ea, cen, eb],
            "desc": f"{rnames[ea]}{res_a[ea]}.{anames[ea]}-{rnames[cen]}{res_a[cen]}.{anames[cen]}-{rnames[eb]}{res_a[eb]}.{anames[eb]}",
            "value": float(sin_a[bad_i]),
        })
    cos_a = np.where(ang_valid, np.sum(v1 * v2, axis=-1) / np.where(ang_valid, n1 * n2, 1.0), 1.0)
    ang_deg = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    ang_errs = np.abs(ang_deg - ath0)

    angle_stats_by_class: Dict[str, Any] = {}
    angle_gt15_items: List[Dict[str, Any]] = []
    angle_gt30_items: List[Dict[str, Any]] = []
    for cls in ("intra_prot", "intra_rna", "inter_prot", "inter_rna"):
        idxs = [k for k, ak in enumerate(akind) if ak == cls and bool(ang_valid[k])]
        n_deg_cls = sum(1 for k, ak in enumerate(akind) if ak == cls and not bool(ang_valid[k]))
        if not idxs:
            angle_stats_by_class[cls] = {"n_valid": 0, "n_degenerate": n_deg_cls, "rmsd_deg": None, "max_abs_err_deg": None, "gt_15deg": 0, "gt_30deg": 0}
            continue
        e_sub = ang_errs[idxs]
        angle_stats_by_class[cls] = {
            "n_valid": len(idxs),
            "n_degenerate": n_deg_cls,
            "rmsd_deg": float(np.sqrt(np.mean(e_sub * e_sub))),
            "max_abs_err_deg": float(np.max(e_sub)),
            "gt_15deg": int((e_sub > 15.0).sum()),
            "gt_30deg": int((e_sub > 30.0).sum()),
        }
        for k_pos, gi_a in enumerate(idxs):
            ev = float(e_sub[k_pos])
            if ev > 15.0:
                ea, cen, eb = int(aijk[gi_a, 0]), int(aijk[gi_a, 1]), int(aijk[gi_a, 2])
                it = {
                    "kind": cls, "atoms": [ea, cen, eb],
                    "desc": f"{rnames[ea]}{res_a[ea]}.{anames[ea]}-{rnames[cen]}{res_a[cen]}.{anames[cen]}-{rnames[eb]}{res_a[eb]}.{anames[eb]}",
                    "angle_deg": float(ang_deg[gi_a]), "ideal_deg": float(ath0[gi_a]), "abs_err_deg": ev,
                }
                angle_gt15_items.append(it)
                if ev > 30.0:
                    angle_gt30_items.append(it)

    # --- Family 2: Stereochemistry & Chirality ---
    cqs = topo["chiral_quartets"]
    chiral_by_kind: Dict[str, Any] = {}
    chiral_flip_items: List[Dict[str, Any]] = []
    chiral_flat_abs_items: List[Dict[str, Any]] = []
    chiral_flat_rel_items: List[Dict[str, Any]] = []
    chiral_near_zero_items: List[Dict[str, Any]] = []

    if cqs:
        q_arr = np.array([q["atoms"] for q in cqs], dtype=np.int64)
        vols = _signed_vol_np(xyz, q_arr)
    else:
        vols = np.zeros((0,), np.float64)

    for ck in ("prot_ca", "prot_cb", "rna_sugar"):
        idxs = [k for k, q in enumerate(cqs) if q["kind"] == ck]
        if not idxs:
            chiral_by_kind[ck] = {
                "n": 0, "flip": 0, "flat_abs_lt_0p10": 0, "flat_rel_lt_0p25": 0,
                "near_zero_unreliable_sign_lt_1e4": 0, "min_signed_vol_ratio": None,
            }
            continue
        flips = flats_abs = flats_rel = near_z = 0
        min_ratio = float("inf")
        for gi_q in idxs:
            q = cqs[gi_q]
            v = float(vols[gi_q])
            s_ref = float(q["ref_sign"])
            v_ref_abs = float(q["ref_abs_vol"])
            ratio = (v * s_ref) / v_ref_abs
            if ratio < min_ratio:
                min_ratio = ratio
            rec = {
                "kind": ck, "atoms": list(q["atoms"]),
                "desc": f"c{q['asym_id']}:{q['res_name']}{q['res_idx_0b']}.{q['center_name']}",
                "signed_vol": v, "ref_signed_vol": s_ref * v_ref_abs, "signed_vol_ratio": float(ratio),
            }
            if v * s_ref < 0.0:
                flips += 1
                chiral_flip_items.append(rec)
            if abs(v) < 0.10:
                flats_abs += 1
                chiral_flat_abs_items.append(rec)
            if abs(v) < 0.25 * v_ref_abs:
                flats_rel += 1
                chiral_flat_rel_items.append(rec)
            if abs(v) < 1e-4:
                near_z += 1
                chiral_near_zero_items.append(rec)
        chiral_by_kind[ck] = {
            "n": len(idxs), "flip": flips, "flat_abs_lt_0p10": flats_abs, "flat_rel_lt_0p25": flats_rel,
            "near_zero_unreliable_sign_lt_1e4": near_z, "min_signed_vol_ratio": float(min_ratio),
        }

    # --- Family 3: Ring Planarity (core vs full_base; rank-checked against point/line collapse!) & Peptide Omega ---
    planar_by_group: Dict[str, Any] = {}
    planar_core_bad_items: List[Dict[str, Any]] = []
    planar_full_bad_items: List[Dict[str, Any]] = []
    for gk in ("rna_base_core", "rna_base_full", "prot_arom_core"):
        rlist = [r for r in topo["planar_rings"] if r["group_kind"] == gk]
        if not rlist:
            planar_by_group[gk] = {"n": 0, "n_valid": 0, "n_degenerate": 0, "max_oop_worst_A": None, "rms_oop_mean_A": None, "nonplanar_max_oop_gt_0p15": 0}
            continue
        max_oops: List[float] = []
        rms_oops: List[float] = []
        n_bad = 0
        n_deg_gk = 0
        for r in rlist:
            pts = xyz[r["atoms"]]
            pc = pts - pts.mean(axis=0, keepdims=True)
            _, sv, vt = np.linalg.svd(pc, full_matrices=False)
            if len(sv) < 2 or float(sv[1]) <= 1e-9:
                # Collapsed to a point or line -> NOT a normal planar ring! Log explicitly as degeneracy!
                n_deg_gk += 1
                coord_degeneracies["degenerate_planar_ring"] += 1
                coord_degeneracy_items.append({
                    "kind": "degenerate_planar_ring",
                    "atoms": list(r["atoms"]),
                    "desc": f"{r['ring_uid']}:c{r['asym_id']}:{r['res_name']}{r['res_idx_0b']}",
                    "value": float(sv[1]) if len(sv) >= 2 else 0.0,
                })
                continue
            normal = vt[-1]
            oop = np.abs(pc @ normal)
            mx = float(oop.max())
            rm = float(np.sqrt(np.mean(oop * oop)))
            max_oops.append(mx)
            rms_oops.append(rm)
            if mx > 0.15:
                n_bad += 1
                item = {
                    "group_kind": gk, "ring_uid": r["ring_uid"],
                    "desc": f"c{r['asym_id']}:{r['res_name']}{r['res_idx_0b']}",
                    "atoms": list(r["atoms"]), "max_oop_A": mx, "rms_oop_A": rm,
                }
                if gk == "rna_base_full":
                    planar_full_bad_items.append(item)
                else:
                    planar_core_bad_items.append(item)
        planar_by_group[gk] = {
            "n": len(rlist),
            "n_valid": len(max_oops),
            "n_degenerate": n_deg_gk,
            "max_oop_worst_A": float(max(max_oops)) if max_oops else None,
            "rms_oop_mean_A": float(np.mean(rms_oops)) if rms_oops else None,
            "nonplanar_max_oop_gt_0p15": n_bad,
        }

    cis_nonpro_items: List[Dict[str, Any]] = []
    cis_prepro_items: List[Dict[str, Any]] = []
    twisted_items: List[Dict[str, Any]] = []
    twisted_noncis_count = 0
    n_omega_valid = 0
    for ospec in gidx["omega_specs"]:
        a0, a1, a2, a3 = ospec["atoms"]
        ang, is_deg = _dihedral_deg_fp64(xyz[a0], xyz[a1], xyz[a2], xyz[a3])
        if is_deg or ang is None:
            coord_degeneracies["degenerate_omega_dihedral"] += 1
            coord_degeneracy_items.append({
                "kind": "degenerate_omega_dihedral", "atoms": list(ospec["atoms"]),
                "desc": f"c{ospec['asym_id']}:r{ospec['res_idx_0b']}->{ospec['next_res_name']}", "value": None,
            })
            continue
        n_omega_valid += 1
        aa = abs(ang)
        rec = {
            "asym_id": ospec["asym_id"], "res_idx_0b": ospec["res_idx_0b"],
            "next_res_name": ospec["next_res_name"], "is_pre_pro": ospec["is_pre_pro"],
            "atoms": list(ospec["atoms"]), "omega_deg": float(ang),
        }
        if aa < 90.0:
            if ospec["is_pre_pro"]:
                cis_prepro_items.append(rec)
            else:
                cis_nonpro_items.append(rec)
        if 30.0 < aa < 150.0:
            twisted_items.append(rec)
            if aa >= 90.0:
                twisted_noncis_count += 1

    # --- Family 4: Exact Möller-Trumbore Ring Piercings (FULL uncapped list stored in family4!) ---
    piercings = _find_exact_ring_piercings_fp64(xyz, topo, gidx)
    coord_degeneracies["degenerate_ring_triangle"] = int(piercings["degenerate_ring_tri_count"])
    coord_degeneracy_items.extend(piercings["degenerate_ring_tri_items"])

    # --- Family 5: 5-Class Non-1-2/Non-1-3 FP64 Steric Overlap Spectrum ---
    steric = _compute_steric_spectrum_fp64(xyz, topo, gidx)

    # --- Family 6B: Intrinsic Single-Structure Descriptors (WITHOUT U or B!) ---
    chain_shape: Dict[str, Any] = {}
    coms_heavy: Dict[int, np.ndarray] = {}
    coms_bb: Dict[int, np.ndarray] = {}
    for cid in (0, 1, 2):
        h_idx = gidx["chain_heavy_atoms"][cid]
        b_idx = topo["chain_bb_atoms_np"][cid]
        xh = xyz[h_idx]
        xb = xyz[b_idx]
        com_h = xh.mean(axis=0)
        com_b = xb.mean(axis=0)
        coms_heavy[cid] = com_h
        coms_bb[cid] = com_b
        rg_h = float(np.sqrt(np.mean(np.sum((xh - com_h) ** 2, axis=-1))))
        rg_b = float(np.sqrt(np.mean(np.sum((xb - com_b) ** 2, axis=-1))))
        e2e = float(np.linalg.norm(xb[-1] - xb[0])) if len(xb) >= 2 else 0.0
        diam_b = float(np.max(np.linalg.norm(xb[:, None, :] - xb[None, :, :], axis=-1))) if len(xb) >= 2 else 0.0
        chain_shape[str(cid)] = {
            "n_heavy_atoms": int(len(h_idx)), "n_bb_atoms": int(len(b_idx)),
            "com_heavy_A": [float(com_h[0]), float(com_h[1]), float(com_h[2])],
            "com_bb_A": [float(com_b[0]), float(com_b[1]), float(com_b[2])],
            "rg_heavy_A": rg_h, "rg_bb_A": rg_b, "end_to_end_bb_A": e2e, "max_diameter_bb_A": diam_b,
        }
    dimer_com_heavy_dist = float(np.linalg.norm(coms_heavy[0] - coms_heavy[1]))
    dimer_com_bb_dist = float(np.linalg.norm(coms_bb[0] - coms_bb[1]))

    # RNA base stacking & base-pair-like proxy (`dist AND |n_i . n_j| >= cos(45 deg)`)
    cos45 = math.cos(math.radians(45.0))
    rbases = gidx["rna_bases_ordered"]
    base_cents: List[Optional[np.ndarray]] = []
    base_norms: List[Optional[np.ndarray]] = []
    base_pts_list: List[np.ndarray] = []
    for rb in rbases:
        pts = xyz[rb["atoms"]]
        base_pts_list.append(pts)
        pc = pts - pts.mean(axis=0, keepdims=True)
        _, sv, vt = np.linalg.svd(pc, full_matrices=False)
        if len(sv) < 2 or float(sv[1]) <= 1e-9:
            coord_degeneracies["degenerate_base_plane_normal"] += 1
            coord_degeneracy_items.append({
                "kind": "degenerate_base_plane_normal", "atoms": list(rb["atoms"]),
                "desc": f"c{rb['asym_id']}:{rb['res_name']}{rb['res_idx_0b']}", "value": float(sv[1]) if len(sv) >= 2 else 0.0,
            })
            base_cents.append(None)
            base_norms.append(None)
        else:
            base_cents.append(pts.mean(axis=0))
            base_norms.append(vt[-1])

    n_rna_stacking = 0
    n_rna_basepair_like = 0
    for i_b in range(len(rbases)):
        ci, ni = base_cents[i_b], base_norms[i_b]
        if ci is None or ni is None:
            continue
        ri = int(rbases[i_b]["res_idx_0b"])
        ai = int(rbases[i_b]["asym_id"])
        for j_b in range(i_b + 1, len(rbases)):
            cj, nj = base_cents[j_b], base_norms[j_b]
            if cj is None or nj is None or int(rbases[j_b]["asym_id"]) != ai:
                continue
            sep = abs(int(rbases[j_b]["res_idx_0b"]) - ri)
            align_ok = abs(float(np.dot(ni, nj))) >= cos45
            if not align_ok:
                continue
            if sep == 1:
                if float(np.linalg.norm(ci - cj)) < 5.0:
                    n_rna_stacking += 1
            elif sep >= 3:
                d_min_bp = float(np.linalg.norm(base_pts_list[i_b][:, None, :] - base_pts_list[j_b][None, :, :], axis=-1).min())
                if d_min_bp < 3.5:
                    n_rna_basepair_like += 1

    # RNA pseudo-torsions eta (L-2) and theta (L-1), plus paired (eta, theta) (L-2, theta_0 excluded!)
    eta_vals: Dict[int, float] = {}
    for es in gidx["eta_specs"]:
        ang, is_deg = _dihedral_deg_fp64(*(xyz[a] for a in es["atoms"]))
        if is_deg or ang is None:
            coord_degeneracies["degenerate_eta_dihedral"] += 1
            coord_degeneracy_items.append({
                "kind": "degenerate_eta_dihedral", "atoms": list(es["atoms"]),
                "desc": f"c{es['asym_id']}:r{es['res_idx_0b']}", "value": None,
            })
        else:
            eta_vals[int(es["res_idx_0b"])] = ang
    theta_vals: Dict[int, float] = {}
    for ts in gidx["theta_specs"]:
        ang, is_deg = _dihedral_deg_fp64(*(xyz[a] for a in ts["atoms"]))
        if is_deg or ang is None:
            coord_degeneracies["degenerate_theta_dihedral"] += 1
            coord_degeneracy_items.append({
                "kind": "degenerate_theta_dihedral", "atoms": list(ts["atoms"]),
                "desc": f"c{ts['asym_id']}:r{ts['res_idx_0b']}", "value": None,
            })
        else:
            theta_vals[int(ts["res_idx_0b"])] = ang
    paired_eta_theta_rids = sorted(set(eta_vals.keys()) & set(theta_vals.keys()))

    # Protein phi, psi & custom_coarse_rama_proxy
    phi_vals: Dict[Tuple[int, int], float] = {}
    for ps in gidx["phi_specs"]:
        ang, is_deg = _dihedral_deg_fp64(*(xyz[a] for a in ps["atoms"]))
        if is_deg or ang is None:
            coord_degeneracies["degenerate_phi_dihedral"] += 1
            coord_degeneracy_items.append({
                "kind": "degenerate_phi_dihedral", "atoms": list(ps["atoms"]),
                "desc": f"c{ps['asym_id']}:{ps['res_name']}{ps['res_idx_0b']}", "value": None,
            })
        else:
            phi_vals[(int(ps["asym_id"]), int(ps["res_idx_0b"]))] = ang
    psi_vals: Dict[Tuple[int, int], float] = {}
    for ps in gidx["psi_specs"]:
        ang, is_deg = _dihedral_deg_fp64(*(xyz[a] for a in ps["atoms"]))
        if is_deg or ang is None:
            coord_degeneracies["degenerate_psi_dihedral"] += 1
            coord_degeneracy_items.append({
                "kind": "degenerate_psi_dihedral", "atoms": list(ps["atoms"]),
                "desc": f"c{ps['asym_id']}:{ps['res_name']}{ps['res_idx_0b']}", "value": None,
            })
        else:
            psi_vals[(int(ps["asym_id"]), int(ps["res_idx_0b"]))] = ang

    rama_counts = {"general": {"n": 0, "outlier": 0}, "GLY": {"n": 0, "outlier": 0}, "PRO": {"n": 0, "outlier": 0}}
    paired_rama_keys = sorted(set(phi_vals.keys()) & set(psi_vals.keys()))
    for key_ar in paired_rama_keys:
        rn = topo["res_meta"][key_ar]["res_name"]
        rc = "GLY" if rn == "GLY" else ("PRO" if rn == "PRO" else "general")
        rama_counts[rc]["n"] += 1
        if not _in_custom_coarse_rama_boxes(phi_vals[key_ar], psi_vals[key_ar], rc):
            rama_counts[rc]["outlier"] += 1
    tot_rama_n = sum(v["n"] for v in rama_counts.values())
    tot_rama_out = sum(v["outlier"] for v in rama_counts.values())

    # 3-category undeterminable ledger (with full per-item degeneracy locations & values!)
    prot_len = int(topo["prot_len"])
    rna_len = int(topo["rna_len"])
    n_gly_total = sum(1 for (aid, rid), rm in topo["res_meta"].items() if rm["mol_type"] == 0 and rm["res_name"] == "GLY")
    n_non_ile_thr_prot = sum(1 for (aid, rid), rm in topo["res_meta"].items() if rm["mol_type"] == 0 and rm["res_name"] not in ("ILE", "THR"))
    undeterminables = {
        "structural_boundary_undeterminables": {
            "prot_phi_nterm_excluded": 2,
            "prot_psi_cterm_excluded": 2,
            "prot_paired_rama_active_exclusions": {"phi_cterm_only": 2, "psi_nterm_only": 2},
            "prot_ca_chiral_gly_excluded": int(n_gly_total),
            "prot_cb_chiral_non_ile_thr_excluded": int(n_non_ile_thr_prot),
            "rna_eta_terminal_excluded": 2 if rna_len >= 2 else rna_len,
            "rna_theta_3prime_excluded": 1 if rna_len >= 1 else 0,
            "rna_paired_eta_theta_active_exclusion_theta_0": 1 if rna_len >= 2 else 0,
        },
        "coordinate_degeneracy_undeterminables": dict(coord_degeneracies),
        "coordinate_degeneracy_items": coord_degeneracy_items,
        "coordinate_degeneracy_total": int(sum(coord_degeneracies.values())),
        "unexpected_topology_parse_undeterminables": list(topo["unexpected_topo_undeterminables"]),
        "unexpected_topology_parse_count": int(len(topo["unexpected_topo_undeterminables"])),
    }

    # Complete per-slot outlier flags (50-item cap applies ONLY here in outliers_by_slot!)
    outlier_flags = {
        "chain_break": {"count": len(chain_break_items), "threshold": "C-N outside [1.0,1.8] or O3'-P outside [1.2,2.1] A", "items": chain_break_items[:OUTLIER_DETAIL_CAP]},
        "bond_err_gt_0p15": {"count": len(bond_gt015_items), "threshold": "|d - d0| > 0.15 A", "items": bond_gt015_items[:OUTLIER_DETAIL_CAP]},
        "bond_err_gt_0p30": {"count": len(bond_gt030_items), "threshold": "|d - d0| > 0.30 A", "items": bond_gt030_items[:OUTLIER_DETAIL_CAP]},
        "angle_err_gt_15deg": {"count": len(angle_gt15_items), "threshold": "|theta - theta0| > 15 deg", "items": angle_gt15_items[:OUTLIER_DETAIL_CAP]},
        "angle_err_gt_30deg": {"count": len(angle_gt30_items), "threshold": "|theta - theta0| > 30 deg", "items": angle_gt30_items[:OUTLIER_DETAIL_CAP]},
        "chiral_flip": {"count": len(chiral_flip_items), "threshold": "V * s_ref < 0", "items": chiral_flip_items[:OUTLIER_DETAIL_CAP]},
        "chiral_flat_abs": {"count": len(chiral_flat_abs_items), "threshold": "|V| < 0.10 A^3", "items": chiral_flat_abs_items[:OUTLIER_DETAIL_CAP]},
        "chiral_flat_rel": {"count": len(chiral_flat_rel_items), "threshold": "|V| < 0.25 * |V_ref|", "items": chiral_flat_rel_items[:OUTLIER_DETAIL_CAP]},
        "chiral_near_zero_sign": {"count": len(chiral_near_zero_items), "threshold": "|V| < 1e-4 A^3", "items": chiral_near_zero_items[:OUTLIER_DETAIL_CAP]},
        "ring_core_nonplanar_gt_0p15": {"count": len(planar_core_bad_items), "threshold": "max|oop| > 0.15 A (core rings)", "items": planar_core_bad_items[:OUTLIER_DETAIL_CAP]},
        "ring_full_nonplanar_gt_0p15": {"count": len(planar_full_bad_items), "threshold": "max|oop| > 0.15 A (full nucleobase)", "items": planar_full_bad_items[:OUTLIER_DETAIL_CAP]},
        "cis_nonpro": {"count": len(cis_nonpro_items), "threshold": "|omega| < 90 deg (non-PRO)", "items": cis_nonpro_items[:OUTLIER_DETAIL_CAP]},
        "twisted_peptide": {"count": len(twisted_items), "threshold": "30 < |omega| < 150 deg", "items": twisted_items[:OUTLIER_DETAIL_CAP]},
        "ring_piercing_primary": {"count": piercings["primary_total"], "threshold": "Moller-Trumbore primary crossing", "items": piercings["crossings_primary"][:OUTLIER_DETAIL_CAP]},
        "ring_piercing_aux_adj_or_same_res": {"count": len(piercings["crossings_auxiliary"]), "threshold": "Moller-Trumbore aux zero-shared crossing", "items": piercings["crossings_auxiliary"][:OUTLIER_DETAIL_CAP]},
        "overlap_lt_1p2": {"count": steric["total_non1213_lt_1p2_raw"], "threshold": "non-1-2/1-3 heavy-atom d < 1.2 A", "items": steric["lt_1p2_details"][:OUTLIER_DETAIL_CAP]},
        "overlap_lt_1p5_non1213": {"count": steric["total_non1213_lt_1p5_raw"], "threshold": "non-1-2/1-3 heavy-atom d < 1.5 A", "items": steric["lt_1p5_details"][:OUTLIER_DETAIL_CAP]},
        "coordinate_degeneracy": {"count": undeterminables["coordinate_degeneracy_total"], "threshold": "any coordinate-induced zero/collinear/rank degeneracy", "items": coord_degeneracy_items[:OUTLIER_DETAIL_CAP]},
    }

    return {
        "family1_bonds_angles_continuity": {
            "bonds_by_class": bond_stats_by_class,
            "angles_by_class": angle_stats_by_class,
            "chain_breaks_total": len(chain_break_items),
            "chain_breaks_prot_CN": sum(1 for x in chain_break_items if x["kind"] == "peptide_CN_break"),
            "chain_breaks_rna_O3P": sum(1 for x in chain_break_items if x["kind"] == "rna_O3P_break"),
            "ca_trace": ca_trace,
            "rna_traces": rna_traces,
        },
        "family2_chirality": {
            "by_kind": chiral_by_kind,
            "total_flips": len(chiral_flip_items),
            "total_flat_abs": len(chiral_flat_abs_items),
            "total_flat_rel": len(chiral_flat_rel_items),
            "total_near_zero_sign": len(chiral_near_zero_items),
        },
        "family3_planarity_and_omega": {
            "ring_planarity_by_group": planar_by_group,
            "omega": {
                "n_valid": n_omega_valid,
                "n_degenerate": coord_degeneracies["degenerate_omega_dihedral"],
                "cis_nonpro": len(cis_nonpro_items),
                "cis_prepro": len(cis_prepro_items),
                "twisted_all": len(twisted_items),
                "twisted_noncis": twisted_noncis_count,
            },
        },
        "family4_ring_piercings": {
            "primary_total": piercings["primary_total"],
            "primary_by_type": piercings["primary_by_type"],
            "aux_same_chain_adj_zero_shared": piercings["aux_same_chain_adj_zero_shared"],
            "aux_same_residue_zero_shared": piercings["aux_same_residue_zero_shared"],
            "degenerate_ring_tri_count": piercings["degenerate_ring_tri_count"],
            # Full uncapped piercing lists per Pre-Lock v2 L155 / §138.2!
            "crossings_primary": piercings["crossings_primary"],
            "crossings_auxiliary": piercings["crossings_auxiliary"],
        },
        "family5_steric_spectrum": {
            "PR": steric["PR"],
            "PP_intra_nonlocal": steric["PP_intra_nonlocal"],
            "PP_inter": steric["PP_inter"],
            "RR_intra_nonlocal": steric["RR_intra_nonlocal"],
            "local_adj_non1213": steric["local_adj_non1213"],
            "total_non1213_lt_1p2_raw": steric["total_non1213_lt_1p2_raw"],
            "total_non1213_lt_1p5_raw": steric["total_non1213_lt_1p5_raw"],
        },
        "family6b_intrinsic_order": {
            "chain_shape": chain_shape,
            "dimer_com_heavy_dist_A": dimer_com_heavy_dist,
            "dimer_com_bb_dist_A": dimer_com_bb_dist,
            "rna_base_stacking_count": n_rna_stacking,
            "rna_base_pair_like_count": n_rna_basepair_like,
            "rna_eta_valid_count": len(eta_vals),
            "rna_theta_valid_count": len(theta_vals),
            "rna_paired_eta_theta_valid_count": len(paired_eta_theta_rids),
            "rna_eta_by_res_deg": {str(k): round(v, 4) for k, v in sorted(eta_vals.items())},
            "rna_theta_by_res_deg": {str(k): round(v, 4) for k, v in sorted(theta_vals.items())},
            "rna_paired_eta_theta_excluded_theta_0_deg": round(theta_vals[0], 4) if 0 in theta_vals else None,
            "prot_phi_valid_count": len(phi_vals),
            "prot_psi_valid_count": len(psi_vals),
            "prot_paired_rama_valid_count": len(paired_rama_keys),
            "prot_phi_by_chain_res_deg": {f"c{a}_r{r}": round(v, 4) for (a, r), v in sorted(phi_vals.items())},
            "prot_psi_by_chain_res_deg": {f"c{a}_r{r}": round(v, 4) for (a, r), v in sorted(psi_vals.items())},
            "prot_paired_rama_excluded_res": {
                "phi_cterm_only": [f"c{cid}_r{prot_len - 1}" for cid in (0, 1)],
                "psi_nterm_only": [f"c{cid}_r0" for cid in (0, 1)],
            },
            "custom_coarse_rama_proxy": {
                "note": "Explicit custom coarse rectangular proxy in (-180,180]; NOT MolProbity KDE.",
                "boxes_deg": {k: [list(b) for b in v] for k, v in CUSTOM_COARSE_RAMA_BOXES.items()},
                "by_class": rama_counts,
                "total_valid": tot_rama_n,
                "total_outlier": tot_rama_out,
                "outlier_fraction": (float(tot_rama_out) / float(tot_rama_n)) if tot_rama_n > 0 else None,
                "outlier_fraction_defined": tot_rama_n > 0,
            },
        },
        "undeterminables": undeterminables,
        "outlier_flags": outlier_flags,
    }


def _sliding_window_kabsch_stats(p_bb: np.ndarray, q_bb: np.ndarray, window_len: int) -> Dict[str, Any]:
    """Sliding-window proper Kabsch RMSD stats along one chain backbone."""
    n = int(p_bb.shape[0])
    L = int(window_len)
    if L > n or L < 3:
        return {
            "window_len": L, "defined": False, "reason": "window_exceeds_chain_len" if L > n else "window_lt_3",
            "n_windows": 0, "median_A": None, "mean_A": None, "p90_A": None, "max_A": None, "top3_worst_starts": [],
        }
    vals = [proper_kabsch_rmsd_np(p_bb[s : s + L], q_bb[s : s + L]) for s in range(n - L + 1)]
    arr = np.array(vals, dtype=np.float64)
    # Deterministic tie-breaking: (-value, start_index)
    order = sorted(range(len(vals)), key=lambda idx: (-vals[idx], idx))
    top3 = [{"start_res_0b": int(i), "rmsd_A": float(vals[i])} for i in order[:3]]
    return {
        "window_len": L, "defined": True, "reason": None, "n_windows": len(vals),
        "median_A": float(np.median(arr)),
        "mean_A": float(np.mean(arr)),
        "p90_A": float(np.percentile(arr, 90, method="linear")),
        "max_A": float(np.max(arr)),
        "top3_worst_starts": top3,
    }


def _intra_chain_lddt_like_vs_ref(
    arm_bb: np.ndarray,
    ref_bb: np.ndarray,
    bands: Sequence[Tuple[str, int, Optional[int]]],
) -> Dict[str, Any]:
    """Relative-to-U/B intra-chain distance preservation (`|i-j|>=4`, `d_ref<=15 A`, NOT native reference!)."""
    n = int(arm_bb.shape[0])
    if n < 5:
        return {bn: {"defined": False, "reason": "empty_distance_band", "n_ref_pairs": 0, "score": None} for bn, _, _ in bands}
    d_ref = np.linalg.norm(ref_bb[:, None, :] - ref_bb[None, :, :], axis=-1)
    d_arm = np.linalg.norm(arm_bb[:, None, :] - arm_bb[None, :, :], axis=-1)
    idx_i, idx_j = np.triu_indices(n, k=4)
    sep = idx_j - idx_i
    dr = d_ref[idx_i, idx_j]
    da = d_arm[idx_i, idx_j]
    in_cut = dr <= 15.0
    out: Dict[str, Any] = {}
    for bname, s_lo, s_hi in bands:
        m = in_cut & (sep >= s_lo) & (sep <= s_hi if s_hi is not None else True)
        cnt = int(m.sum())
        if cnt == 0:
            out[bname] = {"defined": False, "reason": "empty_distance_band", "n_ref_pairs": 0, "score": None}
        else:
            diff = np.abs(da[m] - dr[m])
            score = float(np.mean([(diff <= t).mean() for t in (0.5, 1.0, 2.0, 4.0)]))
            out[bname] = {"defined": True, "reason": None, "n_ref_pairs": cnt, "score": score}
    return out


def _safe_scale_ratio(num_stat: Mapping[str, Any], full_rmsd: float) -> Dict[str, Any]:
    if not num_stat.get("defined", False) or num_stat.get("median_A") is None:
        return {"value": None, "defined": False, "reason": num_stat.get("reason", "numerator_undefined")}
    if full_rmsd <= SCALE_RATIO_MIN_DENOM_A:
        return {"value": None, "defined": False, "reason": "full_chain_rmsd_le_1e-6"}
    return {"value": float(num_stat["median_A"]) / float(full_rmsd), "defined": True, "reason": None}


def eval_structure_vs_ref_multiscale_fp64(
    xyz_arm: np.ndarray,
    xyz_ref: np.ndarray,
    topo: Mapping[str, Any],
) -> Dict[str, Any]:
    """Family 6A: Sliding-window RMSD, scale-separation ratios, combined dimer `0+1` CA RMSD,
    and intra-chain LDDT-like vs reference baseline (`U` or `B`).
    """
    cbb = topo["chain_bb_atoms_np"]
    # Combined homodimer protein chains 0+1 CA proper Kabsch RMSD
    dimer_idx = np.concatenate([cbb[0], cbb[1]])
    dimer_ca_rmsd = proper_kabsch_rmsd_np(xyz_arm[dimer_idx], xyz_ref[dimer_idx])

    # RNA chain 2
    rna_arm, rna_ref = xyz_arm[cbb[2]], xyz_ref[cbb[2]]
    rna_full = proper_kabsch_rmsd_np(rna_arm, rna_ref)
    rna_wins: Dict[str, Any] = {}
    for L in RNA_SLIDING_WINDOWS:
        rna_wins[f"L{L}"] = _sliding_window_kabsch_stats(rna_arm, rna_ref, L)
    rna_wins["L_full"] = _sliding_window_kabsch_stats(rna_arm, rna_ref, len(rna_arm))
    rna_ratios = {
        "R_rna_5_vs_full": _safe_scale_ratio(rna_wins["L5"], rna_full),
        "R_rna_9_vs_full": _safe_scale_ratio(rna_wins["L9"], rna_full),
        "R_rna_15_vs_full": _safe_scale_ratio(rna_wins["L15"], rna_full),
    }
    rna_lddt = _intra_chain_lddt_like_vs_ref(rna_arm, rna_ref, [("short_4_12", 4, 12), ("mid_13_30", 13, 30), ("long_gt30", 31, None)])

    # Protein chains 0 and 1
    prot_out: Dict[str, Any] = {}
    for cid in (0, 1):
        pa, pr = xyz_arm[cbb[cid]], xyz_ref[cbb[cid]]
        pfull = proper_kabsch_rmsd_np(pa, pr)
        pwins: Dict[str, Any] = {}
        for L in PROT_SLIDING_WINDOWS:
            pwins[f"L{L}"] = _sliding_window_kabsch_stats(pa, pr, L)
        pwins["L_full"] = _sliding_window_kabsch_stats(pa, pr, len(pa))
        prot_out[str(cid)] = {
            "full_chain_rmsd_A": pfull,
            "sliding_windows": pwins,
            "scale_ratios": {
                "R_prot_7_vs_full": _safe_scale_ratio(pwins["L7"], pfull),
                "R_prot_15_vs_full": _safe_scale_ratio(pwins["L15"], pfull),
            },
            "intra_lddt_like_vs_ref": _intra_chain_lddt_like_vs_ref(pa, pr, [("short_4_15", 4, 15), ("mid_16_60", 16, 60), ("long_gt60", 61, None)]),
        }

    return {
        "homodimer_chains_0_1_ca_rmsd_A": dimer_ca_rmsd,
        "rna_chain_2": {
            "full_chain_rmsd_A": rna_full,
            "sliding_windows": rna_wins,
            "scale_ratios": rna_ratios,
            "intra_lddt_like_vs_ref": rna_lddt,
        },
        "prot_chains": prot_out,
    }


def eval_pr_pm2_localization(
    pr_pairs: Iterable[Tuple[int, int]],
    restraints: Sequence[Mapping[str, Any]],
    topo: Mapping[str, Any],
    *,
    assigned_copy: Optional[int],  # 0 for *_A, 1 for *_B, None for U/B
) -> Dict[str, Any]:
    """Exact Family 5 PR `<1.5 A` spatial localization within `±2` residues of restraint endpoints."""
    is_p = topo["atom_is_p_np"]
    asym_a = topo["atom_asym_np"]
    res_a = topo["atom_res_np"]

    # Restraint coordinates are 1-based in packets -> convert to 0-based residue_index
    r_pairs_0b = [(int(r["res_a"]) - 1, int(r["res_b"]) - 1) for r in restraints]
    all_p_res = [p0 for p0, _ in r_pairs_0b]
    all_r_res = [r0 for _, r0 in r_pairs_0b]

    pairs_list = list(pr_pairs)
    tot = len(pairs_list)
    both_any = 0
    both_assigned = 0
    either_any = 0

    for a, b in pairs_list:
        pa, ra = (a, b) if bool(is_p[a]) else (b, a)
        p_asym = int(asym_a[pa])
        p_res = int(res_a[pa])
        r_res = int(res_a[ra])

        hit_both_any = any(abs(p_res - rp) <= 2 and abs(r_res - rr) <= 2 for rp, rr in r_pairs_0b)
        if hit_both_any:
            both_any += 1
            if assigned_copy is not None and p_asym == assigned_copy:
                both_assigned += 1
        if any(abs(p_res - rp) <= 2 for rp in all_p_res) or any(abs(r_res - rr) <= 2 for rr in all_r_res):
            either_any += 1

    def _frac(num: int) -> Dict[str, Any]:
        if tot == 0:
            return {"value": None, "defined": False, "reason": "zero_pr_lt15"}
        return {"value": float(num) / float(tot), "defined": True, "reason": None}

    return {
        "pr_lt15_total": tot,
        "both_ends_same_restraint_pm2_any_copy": both_any,
        "both_ends_same_restraint_pm2_any_copy_frac": _frac(both_any),
        "both_ends_same_restraint_pm2_assigned_copy": both_assigned if assigned_copy is not None else None,
        "both_ends_same_restraint_pm2_assigned_copy_defined": assigned_copy is not None,
        "both_ends_same_restraint_pm2_assigned_copy_reason": None if assigned_copy is not None else "unassigned_role",
        "both_ends_same_restraint_pm2_assigned_copy_frac": (
            _frac(both_assigned) if assigned_copy is not None else {"value": None, "defined": False, "reason": "unassigned_role"}
        ),
        "either_end_any_restraint_pm2": either_any,
        "either_end_any_restraint_pm2_frac": _frac(either_any),
        "distal_outside_pm2": int(tot - either_any),
        "distal_outside_pm2_frac": _frac(int(tot - either_any)),
    }


# ---------------------------------------------------------------------------
# 6. Pipeline Core, 3-Denominator Aggregation, & Independent Disk Verifier
# ---------------------------------------------------------------------------

def _scalar_summary(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    """Summarize nullable numeric values cleanly with explicit `n_total` and `n_defined`."""
    defined_v = [float(v) for v in vals if v is not None]
    n_tot = len(vals)
    n_def = len(defined_v)
    if n_def == 0:
        return {"n_total": n_tot, "n_defined": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.array(defined_v, dtype=np.float64)
    return {
        "n_total": n_tot,
        "n_defined": n_def,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _extract_slot_summary_scalars(slot_rec: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Extract key flat scalar metrics from a single evaluated `(arm, sample)` slot record."""
    f1 = slot_rec["intrinsic"]["family1_bonds_angles_continuity"]
    f2 = slot_rec["intrinsic"]["family2_chirality"]
    f3 = slot_rec["intrinsic"]["family3_planarity_and_omega"]
    f4 = slot_rec["intrinsic"]["family4_ring_piercings"]
    f5 = slot_rec["intrinsic"]["family5_steric_spectrum"]
    f6b = slot_rec["intrinsic"]["family6b_intrinsic_order"]
    ms_u = slot_rec["multiscale_vs_U"]
    ms_b = slot_rec["multiscale_vs_B"]
    lg = slot_rec["legacy_fp32_geom"]

    def _ratio_val(d: Mapping[str, Any]) -> Optional[float]:
        return float(d["value"]) if d.get("defined") and d.get("value") is not None else None

    def _win_med(d: Mapping[str, Any]) -> Optional[float]:
        return float(d["median_A"]) if d.get("defined") and d.get("median_A") is not None else None

    def _lddt_s(d: Mapping[str, Any]) -> Optional[float]:
        return float(d["score"]) if d.get("defined") and d.get("score") is not None else None

    return {
        "chain_breaks_total": float(f1["chain_breaks_total"]),
        "chain_breaks_prot_CN": float(f1["chain_breaks_prot_CN"]),
        "chain_breaks_rna_O3P": float(f1["chain_breaks_rna_O3P"]),
        "bond_gt_0p15_total": float(sum(v["gt_0p15"] for v in f1["bonds_by_class"].values())),
        "bond_gt_0p30_total": float(sum(v["gt_0p30"] for v in f1["bonds_by_class"].values())),
        "angle_gt_15deg_total": float(sum(v["gt_15deg"] for v in f1["angles_by_class"].values())),
        "angle_gt_30deg_total": float(sum(v["gt_30deg"] for v in f1["angles_by_class"].values())),
        "chiral_flip_total": float(f2["total_flips"]),
        "chiral_flip_prot_ca": float(f2["by_kind"]["prot_ca"]["flip"]),
        "chiral_flip_rna_sugar": float(f2["by_kind"]["rna_sugar"]["flip"]),
        "chiral_flat_abs_total": float(f2["total_flat_abs"]),
        "chiral_flat_rel_total": float(f2["total_flat_rel"]),
        "ring_core_nonplanar_gt_0p15": float(
            f3["ring_planarity_by_group"]["rna_base_core"]["nonplanar_max_oop_gt_0p15"]
            + f3["ring_planarity_by_group"]["prot_arom_core"]["nonplanar_max_oop_gt_0p15"]
        ),
        "ring_full_rna_nonplanar_gt_0p15": float(f3["ring_planarity_by_group"]["rna_base_full"]["nonplanar_max_oop_gt_0p15"]),
        "omega_cis_nonpro": float(f3["omega"]["cis_nonpro"]),
        "omega_twisted_all": float(f3["omega"]["twisted_all"]),
        "ring_piercing_primary_total": float(f4["primary_total"]),
        "ring_piercing_aux_total": float(f4["aux_same_chain_adj_zero_shared"] + f4["aux_same_residue_zero_shared"]),
        "steric_total_non1213_lt_1p2_raw": float(f5["total_non1213_lt_1p2_raw"]),
        "steric_total_non1213_lt_1p5_raw": float(f5["total_non1213_lt_1p5_raw"]),
        "steric_pr_lt_1p2": float(f5["PR"]["lt_1p2"]),
        "steric_pr_lt_1p5": float(f5["PR"]["lt_1p5"]),
        "steric_pr_lt_2p0": float(f5["PR"]["lt_2p0"]),
        "steric_pr_lt_2p2": float(f5["PR"]["lt_2p2"]),
        "steric_pr_dmin_A": f5["PR"]["d_min_A"],
        "steric_pp_intra_lt_1p5_raw": float(f5["PP_intra_nonlocal"]["raw"]["lt_1p5"]),
        "steric_pp_inter_lt_1p5_raw": float(f5["PP_inter"]["raw"]["lt_1p5"]),
        "steric_rr_intra_lt_1p5": float(f5["RR_intra_nonlocal"]["lt_1p5"]),
        "steric_local_adj_lt_1p5": float(f5["local_adj_non1213"]["lt_1p5"]),
        "legacy_fp32_pr_lt15_total": float(lg["pr_lt15_total"]),
        "legacy_fp32_sn_lt15_total": float(lg["sn_lt15_total"]),
        "rna_rg_heavy_A": float(f6b["chain_shape"]["2"]["rg_heavy_A"]),
        "prot0_rg_heavy_A": float(f6b["chain_shape"]["0"]["rg_heavy_A"]),
        "prot1_rg_heavy_A": float(f6b["chain_shape"]["1"]["rg_heavy_A"]),
        "dimer_com_heavy_dist_A": float(f6b["dimer_com_heavy_dist_A"]),
        "rna_base_stacking_count": float(f6b["rna_base_stacking_count"]),
        "rna_base_pair_like_count": float(f6b["rna_base_pair_like_count"]),
        "custom_coarse_rama_outlier_frac": f6b["custom_coarse_rama_proxy"]["outlier_fraction"],
        "coord_degeneracy_total": float(slot_rec["intrinsic"]["undeterminables"]["coordinate_degeneracy_total"]),
        "homodimer_0_1_ca_rmsd_vs_U_A": float(ms_u["homodimer_chains_0_1_ca_rmsd_A"]),
        "rna_full_rmsd_vs_U_A": float(ms_u["rna_chain_2"]["full_chain_rmsd_A"]),
        "rna_L5_med_rmsd_vs_U_A": _win_med(ms_u["rna_chain_2"]["sliding_windows"]["L5"]),
        "rna_L9_med_rmsd_vs_U_A": _win_med(ms_u["rna_chain_2"]["sliding_windows"]["L9"]),
        "rna_L15_med_rmsd_vs_U_A": _win_med(ms_u["rna_chain_2"]["sliding_windows"]["L15"]),
        "rna_L25_med_rmsd_vs_U_A": _win_med(ms_u["rna_chain_2"]["sliding_windows"]["L25"]),
        "R_rna_5_vs_full_vs_U": _ratio_val(ms_u["rna_chain_2"]["scale_ratios"]["R_rna_5_vs_full"]),
        "R_rna_9_vs_full_vs_U": _ratio_val(ms_u["rna_chain_2"]["scale_ratios"]["R_rna_9_vs_full"]),
        "R_rna_15_vs_full_vs_U": _ratio_val(ms_u["rna_chain_2"]["scale_ratios"]["R_rna_15_vs_full"]),
        "rna_intra_lddt_short_vs_U": _lddt_s(ms_u["rna_chain_2"]["intra_lddt_like_vs_ref"]["short_4_12"]),
        "rna_intra_lddt_mid_vs_U": _lddt_s(ms_u["rna_chain_2"]["intra_lddt_like_vs_ref"]["mid_13_30"]),
        "rna_intra_lddt_long_vs_U": _lddt_s(ms_u["rna_chain_2"]["intra_lddt_like_vs_ref"]["long_gt30"]),
        "prot0_full_rmsd_vs_U_A": float(ms_u["prot_chains"]["0"]["full_chain_rmsd_A"]),
        "prot1_full_rmsd_vs_U_A": float(ms_u["prot_chains"]["1"]["full_chain_rmsd_A"]),
        "prot0_L15_med_rmsd_vs_U_A": _win_med(ms_u["prot_chains"]["0"]["sliding_windows"]["L15"]),
        "prot1_L15_med_rmsd_vs_U_A": _win_med(ms_u["prot_chains"]["1"]["sliding_windows"]["L15"]),
        "R_prot0_15_vs_full_vs_U": _ratio_val(ms_u["prot_chains"]["0"]["scale_ratios"]["R_prot_15_vs_full"]),
        "R_prot1_15_vs_full_vs_U": _ratio_val(ms_u["prot_chains"]["1"]["scale_ratios"]["R_prot_15_vs_full"]),
        # Independent actual vs_B multiscale metrics (NEVER conflated with M(x,U) - M(B,U)!)
        "homodimer_0_1_ca_rmsd_vs_B_A": float(ms_b["homodimer_chains_0_1_ca_rmsd_A"]),
        "rna_full_rmsd_vs_B_A": float(ms_b["rna_chain_2"]["full_chain_rmsd_A"]),
        "rna_L5_med_rmsd_vs_B_A": _win_med(ms_b["rna_chain_2"]["sliding_windows"]["L5"]),
        "rna_L9_med_rmsd_vs_B_A": _win_med(ms_b["rna_chain_2"]["sliding_windows"]["L9"]),
        "rna_L15_med_rmsd_vs_B_A": _win_med(ms_b["rna_chain_2"]["sliding_windows"]["L15"]),
        "rna_L25_med_rmsd_vs_B_A": _win_med(ms_b["rna_chain_2"]["sliding_windows"]["L25"]),
        "R_rna_5_vs_full_vs_B": _ratio_val(ms_b["rna_chain_2"]["scale_ratios"]["R_rna_5_vs_full"]),
        "R_rna_9_vs_full_vs_B": _ratio_val(ms_b["rna_chain_2"]["scale_ratios"]["R_rna_9_vs_full"]),
        "R_rna_15_vs_full_vs_B": _ratio_val(ms_b["rna_chain_2"]["scale_ratios"]["R_rna_15_vs_full"]),
        "rna_intra_lddt_short_vs_B": _lddt_s(ms_b["rna_chain_2"]["intra_lddt_like_vs_ref"]["short_4_12"]),
        "rna_intra_lddt_mid_vs_B": _lddt_s(ms_b["rna_chain_2"]["intra_lddt_like_vs_ref"]["mid_13_30"]),
        "rna_intra_lddt_long_vs_B": _lddt_s(ms_b["rna_chain_2"]["intra_lddt_like_vs_ref"]["long_gt30"]),
        "prot0_full_rmsd_vs_B_A": float(ms_b["prot_chains"]["0"]["full_chain_rmsd_A"]),
        "prot1_full_rmsd_vs_B_A": float(ms_b["prot_chains"]["1"]["full_chain_rmsd_A"]),
        "prot0_L15_med_rmsd_vs_B_A": _win_med(ms_b["prot_chains"]["0"]["sliding_windows"]["L15"]),
        "prot1_L15_med_rmsd_vs_B_A": _win_med(ms_b["prot_chains"]["1"]["sliding_windows"]["L15"]),
        "R_prot0_15_vs_full_vs_B": _ratio_val(ms_b["prot_chains"]["0"]["scale_ratios"]["R_prot_15_vs_full"]),
        "R_prot1_15_vs_full_vs_B": _ratio_val(ms_b["prot_chains"]["1"]["scale_ratios"]["R_prot_15_vs_full"]),
    }


def _aggregate_slot_scalars(slot_recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not slot_recs:
        return {}
    all_maps = [_extract_slot_summary_scalars(r) for r in slot_recs]
    keys = sorted(all_maps[0].keys())
    return {k: _scalar_summary([m[k] for m in all_maps]) for k in keys}


def _aggregate_paired_deltas(
    arm_slots: Sequence[Mapping[str, Any]],
    ref_slots_by_sample: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Paired delta `metric(arm, s) - metric(ref, s)` across matching sample indices `s`."""
    if not arm_slots:
        return {}
    ref_maps = {int(s): _extract_slot_summary_scalars(r) for s, r in ref_slots_by_sample.items()}
    sample_maps = [(int(r["sample_idx"]), _extract_slot_summary_scalars(r)) for r in arm_slots]
    keys = sorted(sample_maps[0][1].keys())
    out: Dict[str, Any] = {}
    for k in keys:
        deltas: List[Optional[float]] = []
        for s_idx, m in sample_maps:
            va = m[k]
            vr = ref_maps[s_idx][k]
            deltas.append(float(va - vr) if (va is not None and vr is not None) else None)
        out[k] = _scalar_summary(deltas)
    return out


def aggregate_stage1b_three_denominators(
    *,
    slots_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    unique_group_members: Mapping[str, Sequence[str]],
    pids: Sequence[str],
) -> Dict[str, Any]:
    """Build ALL 3 strictly separate Stage-1B summary denominators + worst-3 unique-group rankings."""
    arm_keys = sorted(slots_by_arm.keys())
    u_by_s = {int(r["sample_idx"]): r for r in slots_by_arm["U"]}
    b_by_s = {int(r["sample_idx"]): r for r in slots_by_arm["B"]}

    # 1. `formal_90_slots` (`18 arms x S samples`)
    formal_all = [r for ak in arm_keys for r in slots_by_arm[ak]]
    formal_90 = {
        "denominator_label": f"formal_{len(formal_all)}_slots",
        "n_arms": len(arm_keys),
        "n_slots": len(formal_all),
        "pooled_absolute": _aggregate_slot_scalars(formal_all),
        "pooled_delta_vs_U": _aggregate_paired_deltas(formal_all, u_by_s),
        "pooled_delta_vs_B": _aggregate_paired_deltas(formal_all, b_by_s),
    }

    # 2. `dedup_16_groups_80_slots` (one canonical arm per unique tensor SHA x S samples)
    rep_arms = [members[0] for _, members in sorted(unique_group_members.items())]
    dedup_all = [r for ak in rep_arms for r in slots_by_arm[ak]]
    dedup_80 = {
        "denominator_label": f"dedup_{len(rep_arms)}_groups_{len(dedup_all)}_slots",
        "note": "Deduplicated across identical arm-level coordinate tensors (e.g. pkt_06__W_A/B == pkt_01__C_A/B); represents sample slots across unique arm tensors, NOT claiming every sample is structurally unique.",
        "n_unique_arm_tensor_groups": len(rep_arms),
        "n_slots": len(dedup_all),
        "representative_arm_keys": rep_arms,
        "pooled_absolute": _aggregate_slot_scalars(dedup_all),
        "pooled_delta_vs_U": _aggregate_paired_deltas(dedup_all, u_by_s),
        "pooled_delta_vs_B": _aggregate_paired_deltas(dedup_all, b_by_s),
    }

    # 3. `per_packet_paired_20_slots` (4 packets x S samples per role `U, B, C_A, C_B, W_A, W_B`)
    by_role: Dict[str, Any] = {}
    for role in ALL_ROLES:
        role_slots: List[Mapping[str, Any]] = []
        per_pkt_role: Dict[str, Any] = {}
        for pid in pids:
            ak = role if role in ("U", "B") else f"{pid}__{role}"
            slist = list(slots_by_arm[ak])
            role_slots.extend(slist)
            per_pkt_role[pid] = {
                "arm_key": ak,
                "absolute": _aggregate_slot_scalars(slist),
                "delta_vs_U": _aggregate_paired_deltas(slist, u_by_s),
                "delta_vs_B": _aggregate_paired_deltas(slist, b_by_s),
            }
        by_role[role] = {
            "n_paired_slots": len(role_slots),
            "absolute": _aggregate_slot_scalars(role_slots),
            "delta_vs_U": _aggregate_paired_deltas(role_slots, u_by_s),
            "delta_vs_B": _aggregate_paired_deltas(role_slots, b_by_s),
            "per_packet": per_pkt_role,
        }

    # Deterministic top-3 worst slots across the unique arm tensor groups for key diagnostics
    top3_worst: Dict[str, List[Dict[str, Any]]] = {}
    for mkey in ("legacy_fp32_pr_lt15_total", "legacy_fp32_sn_lt15_total", "rna_L9_med_rmsd_vs_U_A", "rna_full_rmsd_vs_U_A"):
        scored: List[Tuple[float, str, int, str]] = []
        for r in dedup_all:
            sc = _extract_slot_summary_scalars(r)[mkey]
            if sc is not None:
                scored.append((float(sc), str(r["arm_key"]), int(r["sample_idx"]), str(r["unique_coord_group_id"])))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        top3_worst[mkey] = [
            {"arm_key": ak, "sample_idx": si, "unique_coord_group_id": ug, "value": val}
            for (val, ak, si, ug) in scored[:3]
        ]

    return {
        "formal_90_slots": formal_90,
        "dedup_unique_groups_slots": dedup_80,
        "per_packet_paired_by_role": by_role,
        "top3_worst_unique_group_slots": top3_worst,
    }


def _build_topo_arrays_from_sidecar(sidecar: Mapping[str, Any]) -> Dict[str, Any]:
    """Build minimal atom lookup arrays purely from sidecar JSON for independent PR ±2 rebuild."""
    atoms = sidecar["atoms"]
    return {
        "atom_is_p_np": np.array([int(a["mol_type"]) == int(boltz_const.chain_type_ids["PROTEIN"]) for a in atoms], dtype=bool),
        "atom_asym_np": np.array([int(a["asym_id"]) for a in atoms], dtype=np.int64),
        "atom_res_np": np.array([int(a["res_idx_0b"]) for a in atoms], dtype=np.int64),
    }


def rebuild_pr_pm2_localization_from_slots(
    *,
    slots_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    arm_to_unique_group: Mapping[str, str],
    canonical_restraints_by_pid: Mapping[str, Mapping[str, Any]],
    pids: Sequence[str],
    topo_arrays: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Deterministically build/rebuild `part_b_pr_pm2_localization` purely from per-slot FP64 PR pairs,
    sidecar atom arrays, and canonical packet restraints.
    """
    pr_loc: Dict[str, Dict[str, Any]] = {}
    for pid in pids:
        c_restr = canonical_restraints_by_pid[pid]["c_sorted_restraints"]
        w_restr = canonical_restraints_by_pid[pid]["w_restraints"]
        pr_loc[pid] = {}
        for role in ALL_ROLES:
            ak = role if role in ("U", "B") else f"{pid}__{role}"
            acopy = 0 if role.endswith("_A") else (1 if role.endswith("_B") else None)
            arm_slots = slots_by_arm[ak]
            per_s_c = [
                eval_pr_pm2_localization(
                    [(int(p[0]), int(p[1])) for p in sr["legacy_fp32_geom"]["pr_lt15_pairs_fp64"]],
                    c_restr,
                    topo_arrays,
                    assigned_copy=acopy,
                )
                for sr in arm_slots
            ]
            entry: Dict[str, Any] = {
                "arm_key": ak,
                "unique_coord_group_id": arm_to_unique_group[ak],
                "against_original_C_fp64_by_sample": per_s_c,
                "against_original_C_fp64_mean": {
                    k: _scalar_summary([(r[k]["value"] if isinstance(r[k], dict) else r[k]) for r in per_s_c])
                    for k in (
                        "pr_lt15_total",
                        "both_ends_same_restraint_pm2_any_copy",
                        "both_ends_same_restraint_pm2_any_copy_frac",
                        "both_ends_same_restraint_pm2_assigned_copy",
                        "both_ends_same_restraint_pm2_assigned_copy_frac",
                        "either_end_any_restraint_pm2",
                        "either_end_any_restraint_pm2_frac",
                        "distal_outside_pm2",
                        "distal_outside_pm2_frac",
                    )
                },
            }
            if role in ("W_A", "W_B"):
                per_s_w = [
                    eval_pr_pm2_localization(
                        [(int(p[0]), int(p[1])) for p in sr["legacy_fp32_geom"]["pr_lt15_pairs_fp64"]],
                        w_restr,
                        topo_arrays,
                        assigned_copy=acopy,
                    )
                    for sr in arm_slots
                ]
                entry["against_self_W_fp64_by_sample"] = per_s_w
            pr_loc[pid][role] = entry
    return pr_loc


def rebuild_outliers_by_slot_from_slots(
    slots_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    ordered_arm_keys: Sequence[str],
) -> List[Dict[str, Any]]:
    """Deterministically build/rebuild `outliers_by_slot` purely from `slots_by_arm`."""
    out: List[Dict[str, Any]] = []
    for ak in ordered_arm_keys:
        for sr in slots_by_arm[ak]:
            triggered = {fk: fv for fk, fv in sr["intrinsic"]["outlier_flags"].items() if int(fv["count"]) > 0}
            if triggered:
                out.append({
                    "arm_key": ak,
                    "sample_idx": int(sr["sample_idx"]),
                    "unique_coord_group_id": sr["unique_coord_group_id"],
                    "n_flags_triggered": len(triggered),
                    "triggered_flags": triggered,
                })
    return out


def execute_stage1b_audit_core(
    *,
    stage1_bundle_dir: Path,
    expected_stage1_file_shas: Mapping[str, str],
    base_topo_pkg: Mapping[str, Any],
    packets_by_id: Mapping[str, Mapping[str, Any]],
    provenance: Mapping[str, Any],
    out_dir: Path,
    run_mode: str,
    publisher: Optional[ExclusiveRunPublisher] = None,
    before_snap: Optional[Mapping[str, Mapping[str, Any]]] = None,
    expected_pids: Sequence[str] = SELECTED_9N9C_PIDS,
    expected_S: int = EXPECTED_MULTIPLICITY,
    expected_a_pad: Optional[int] = None,
    expected_n_unique_groups: int = 16,
    expected_duplicate_pairs: Sequence[Tuple[str, str]] = EXPECTED_DUPLICATE_ARM_PAIRS,
    _post_write_before_final_readonly_hook: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Unified Stage-1B read-only audit core (shared identically by synthetic T8/T9 and real 9N9C!).
    - Takes/uses `before_snap` BEFORE reading Stage-1 lock.
    - Runs final `verify_readonly_bundle_unchanged` INSIDE `_post_write_verifier` BEFORE `_committed=True`
      so ANY failure (including final read-only check!) rolls back cleanly to solely `0444 RUN_FAILED.json`.
    """
    if publisher is None:
        with ExclusiveRunPublisher(out_dir) as owned_pub:
            return execute_stage1b_audit_core(
                stage1_bundle_dir=stage1_bundle_dir,
                expected_stage1_file_shas=expected_stage1_file_shas,
                base_topo_pkg=base_topo_pkg,
                packets_by_id=packets_by_id,
                provenance=provenance,
                out_dir=out_dir,
                run_mode=run_mode,
                publisher=owned_pub,
                before_snap=before_snap,
                expected_pids=expected_pids,
                expected_S=expected_S,
                expected_a_pad=expected_a_pad,
                expected_n_unique_groups=expected_n_unique_groups,
                expected_duplicate_pairs=expected_duplicate_pairs,
                _post_write_before_final_readonly_hook=_post_write_before_final_readonly_hook,
            )

    t0 = time.perf_counter()
    snap0 = dict(before_snap) if before_snap is not None else snapshot_readonly_bundle(stage1_bundle_dir, expected_stage1_file_shas)

    # Load frozen Stage-1 manifest, lock JSON & raw coordinate dicts read-only on CPU (`weights_only=True`)
    lock_path = stage1_bundle_dir / "stage1_9N9C_u_boltz2_blind_lock.json"
    raw_pt_path = stage1_bundle_dir / "stage1_9N9C_u_boltz2_raw_coords.pt"
    r2_pt_path = stage1_bundle_dir / "r2_repeat_excluded_coords.pt"
    manifest_path = stage1_bundle_dir / "PUBLISH_MANIFEST.json"

    stage1_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(stage1_manifest.get("status") == "PUBLISHED_0444_VERIFIED", "Stage-1 manifest status invalid")
    s1_mfiles = stage1_manifest.get("files", {})
    exp_s1_payloads = [
        "r2_repeat_excluded_coords.pt",
        "stage1_9N9C_u_boltz2_blind_lock.json",
        "stage1_9N9C_u_boltz2_raw_coords.pt",
    ]
    _require(sorted(s1_mfiles.keys()) == exp_s1_payloads, f"Stage-1 manifest files mismatch: {sorted(s1_mfiles.keys())}")
    for fn in exp_s1_payloads:
        entry = s1_mfiles[fn]
        _require(entry.get("mode") == "0444", f"Stage-1 manifest {fn} mode != 0444")
        _require(int(entry["size_bytes"]) == int(snap0[fn]["size"]), f"Stage-1 manifest {fn} size_bytes mismatch")
        _require(str(entry["sha256"]) == str(snap0[fn]["sha256"]), f"Stage-1 manifest {fn} sha256 mismatch")

    stage1_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    raw_coords_dict = torch.load(str(raw_pt_path), map_location="cpu", weights_only=True)
    r2_coords_dict = torch.load(str(r2_pt_path), map_location="cpu", weights_only=True)

    # Gate G_TOPO: cross-check rebuilt topology (including t_pad!) against Stage-1 lock hashes!
    topo = base_topo_pkg["runtime_topo"]
    sidecar = base_topo_pkg["sidecar"]
    _require(int(topo["n_valid_tokens"]) == int(stage1_lock["topology"]["n_valid_tokens"]), "G_TOPO: n_valid_tokens mismatch")
    _require(int(topo["t_pad"]) == int(stage1_lock["topology"]["t_pad"]), "G_TOPO: t_pad mismatch")
    _require(int(topo["n_valid_atoms"]) == int(stage1_lock["topology"]["n_valid_atoms"]), "G_TOPO: n_valid_atoms mismatch")
    _require(int(topo["a_pad"]) == int(stage1_lock["topology"]["a_pad"]), "G_TOPO: a_pad mismatch")
    if expected_a_pad is not None:
        _require(int(topo["a_pad"]) == int(expected_a_pad), f"G_TOPO: a_pad {topo['a_pad']} != expected {expected_a_pad}")
    _require(
        topo["atom_names_sha256"] == stage1_lock["topology"]["atom_names_sha256"],
        f"G_TOPO: atom_names_sha256 mismatch: {topo['atom_names_sha256']} != {stage1_lock['topology']['atom_names_sha256']}",
    )
    _require(
        base_topo_pkg["shared_shas"] == stage1_lock["shared_feats_base_shas"],
        "G_TOPO: shared_feats_base_shas mismatch vs Stage-1 lock!",
    )
    _require(
        base_topo_pkg["shared_digest"] == stage1_lock["shared_feats_base_digest"],
        "G_TOPO: shared_feats_base_digest mismatch vs Stage-1 lock!",
    )
    _require(
        len(topo["unexpected_topo_undeterminables"]) == 0,
        f"G_AUDIT_COMPLETENESS: unexpected topology undeterminables: {topo['unexpected_topo_undeterminables']}",
    )

    # Gate G_REVERIFY_S1: independent Legacy FP32 replay + true-FP64 Huber & boundary audit
    reverify = reverify_stage1_legacy_fp32_from_raw_coords(
        stage1_lock=stage1_lock,
        raw_coords_dict=raw_coords_dict,
        r2_coords_dict=r2_coords_dict,
        packets_by_id=packets_by_id,
        topo=topo,
        expected_pids=expected_pids,
        expected_S=expected_S,
        expected_a_pad=expected_a_pad,
        expected_n_unique_groups=expected_n_unique_groups,
        expected_duplicate_pairs=expected_duplicate_pairs,
    )

    # Part B: FP64 6-family intrinsic geometry & multi-scale decomposition
    gidx = _precompute_fast_geom_index(topo)
    N_valid = int(topo["n_valid_atoms"])
    pids = list(expected_pids)
    expected_arm_keys = ["U", "B"] + [f"{pid}__{role}" for pid in pids for role in ("C_A", "C_B", "W_A", "W_B")]
    S = int(expected_S)

    x_u_f64 = raw_coords_dict["U"][:, :N_valid, :].detach().cpu().numpy().astype(np.float64)
    x_b_f64 = raw_coords_dict["B"][:, :N_valid, :].detach().cpu().numpy().astype(np.float64)

    cache_by_ug: Dict[str, List[Dict[str, Any]]] = {}
    for ug_id, members in sorted(reverify["unique_group_members"].items()):
        rep_ak = members[0]
        xa_f64 = raw_coords_dict[rep_ak][:, :N_valid, :].detach().cpu().numpy().astype(np.float64)
        for other_ak in members[1:]:
            _require(torch.equal(raw_coords_dict[other_ak], raw_coords_dict[rep_ak]), f"Duplicate group {ug_id} tensor mismatch!")
        ug_slots: List[Dict[str, Any]] = []
        for s in range(S):
            intr = eval_single_structure_intrinsic_geom_fp64(xa_f64[s], topo, gidx)
            _require(intr["undeterminables"]["unexpected_topology_parse_count"] == 0, f"Unexpected undeterminables in {rep_ak} s={s}")
            ms_u = eval_structure_vs_ref_multiscale_fp64(xa_f64[s], x_u_f64[s], topo)
            ms_b = eval_structure_vs_ref_multiscale_fp64(xa_f64[s], x_b_f64[s], topo)
            ug_slots.append({"intrinsic": intr, "multiscale_vs_U": ms_u, "multiscale_vs_B": ms_b})
        cache_by_ug[ug_id] = ug_slots

    slots_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for ak in expected_arm_keys:
        ug_id = reverify["arm_to_unique_group"][ak]
        arm_list: List[Dict[str, Any]] = []
        for s in range(S):
            cached = cache_by_ug[ug_id][s]
            arm_list.append({
                "arm_key": ak,
                "sample_idx": int(s),
                "unique_coord_group_id": ug_id,
                "coord_sha256": reverify["arm_coord_shas"][ak],
                "legacy_fp32_geom": reverify["geom_90_legacy_fp32"][ak][s],
                "intrinsic": cached["intrinsic"],
                "multiscale_vs_U": cached["multiscale_vs_U"],
                "multiscale_vs_B": cached["multiscale_vs_B"],
            })
        slots_by_arm[ak] = arm_list

    outliers_by_slot = rebuild_outliers_by_slot_from_slots(slots_by_arm, expected_arm_keys)
    pr_localization_by_packet_role = rebuild_pr_pm2_localization_from_slots(
        slots_by_arm=slots_by_arm,
        arm_to_unique_group=reverify["arm_to_unique_group"],
        canonical_restraints_by_pid=reverify["canonical_restraints_by_pid"],
        pids=pids,
        topo_arrays=topo,
    )
    summaries = aggregate_stage1b_three_denominators(
        slots_by_arm=slots_by_arm,
        unique_group_members=reverify["unique_group_members"],
        pids=pids,
    )

    reverify_clean = {
        k: v for k, v in reverify.items()
        if k not in ("geom_90_legacy_fp32", "pr_sets_f32_by_arm", "pr_sets_f64_by_arm")
    }
    sidecar_bytes = strict_json_dumps(sidecar).encode("utf-8")
    sidecar_sha = sha256_bytes(sidecar_bytes)

    audit_obj: Dict[str, Any] = {
        "schema": "phase5_card3_stage1b_intrinsic_geom_audit_v2",
        "run_mode": run_mode,
        "non_retroactive_notice": "Stage-1 formal verdict STOP_AT_BLIND_DIAGNOSTIC (3339f7db) is permanently preserved; Stage-1B carries ZERO functional gating and is strictly read-only/descriptive.",
        "stage1_preserved_verdict": stage1_lock["verdict"],
        "technical_gates": {
            "G_TOPO": True,
            "G_REVERIFY_S1": True,
            "G_AUDIT_COMPLETENESS": True,
            "G_READONLY_INTEGRITY": True,
            "all_technical_gates_pass": True,
        },
        "provenance": dict(provenance),
        "sidecar_binding": {
            "sidecar_filename": "boltz2_9n9c_8013_ref_free_topology.json",
            "sidecar_sha256": sidecar_sha,
            "sidecar_bytes": len(sidecar_bytes),
            "stage1_binding_shas": sidecar["stage1_binding_shas"],
            "ccd_mol_pkl_shas": sidecar["ccd_reference_policy"]["ccd_mol_pkl_shas"],
            "ref_pos_conformer_consistency_audit": sidecar["ccd_reference_policy"]["ref_pos_conformer_consistency_audit"],
        },
        "packet_ids": pids,
        "part_a_legacy_fp32_reverification": reverify_clean,
        "part_b_summaries_three_denominators": summaries,
        "part_b_pr_pm2_localization": pr_localization_by_packet_role,
        "outliers_by_slot": outliers_by_slot,
        "slots_by_arm": slots_by_arm,
        "wall_seconds": round(time.perf_counter() - t0, 3) if run_mode == "REAL_9N9C_STAGE1B_READONLY" else 0.0,
    }
    audit_bytes = strict_json_dumps(audit_obj).encode("utf-8")

    def _post_write_verifier(pub_dir: Path) -> None:
        verify_published_stage1b_bundle_roundtrip(
            pub_dir,
            expected_stage1_lock_shas=sidecar["stage1_binding_shas"],
            expected_pids=expected_pids,
            expected_n_arms=18,
            expected_n_samples=S,
            expected_n_unique_groups=expected_n_unique_groups,
        )
        # Optional test-only hook right before final read-only integrity check (to prove rollback on ONLY final check failure!)
        if _post_write_before_final_readonly_hook is not None:
            _post_write_before_final_readonly_hook()
        # Final G_READONLY_INTEGRITY runs INSIDE verifier BEFORE `_committed = True`!
        verify_readonly_bundle_unchanged(stage1_bundle_dir, snap0, expected_stage1_file_shas)

    pub_info = publisher.commit_0444(
        {
            "stage1b_9N9C_u_intrinsic_geom_audit.json": audit_bytes,
            "boltz2_9n9c_8013_ref_free_topology.json": sidecar_bytes,
        },
        verifier_fn=_post_write_verifier,
    )
    return {
        "publish_info": pub_info,
        "audit_obj": audit_obj,
        "sidecar_obj": sidecar,
    }


def verify_published_stage1b_bundle_roundtrip(
    pub_dir: Path,
    *,
    expected_stage1_lock_shas: Optional[Mapping[str, str]] = None,
    expected_pids: Sequence[str] = SELECTED_9N9C_PIDS,
    expected_n_arms: int = 18,
    expected_n_samples: int = EXPECTED_MULTIPLICITY,
    expected_n_unique_groups: int = 16,
) -> Dict[str, Any]:
    """Independent post-write disk round-trip verifier:
    1. Exact 3-file `0444` bundle check + manifest `mode/size_bytes/sha256` match.
    2. Standalone sidecar tensor reconstruction (`verify_sidecar_standalone_rebuild`) vs Stage-1 SHAs.
    3. Full 3-denominator summary re-aggregation from `slots_by_arm`.
    4. Full `part_b_pr_pm2_localization` rebuild from `slots_by_arm` + `sidecar` + canonical restraints.
    5. Full `outliers_by_slot` rebuild from `slots_by_arm[*].intrinsic.outlier_flags`.
    """
    pub_dir = Path(pub_dir)
    expected_files = [
        "PUBLISH_MANIFEST.json",
        "boltz2_9n9c_8013_ref_free_topology.json",
        "stage1b_9N9C_u_intrinsic_geom_audit.json",
    ]
    actual_files = sorted(p.name for p in pub_dir.iterdir())
    _require(actual_files == expected_files, f"Published Stage-1B file set mismatch: {actual_files} != {expected_files}")

    for fn in expected_files:
        fp = pub_dir / fn
        mode = stat.S_IMODE(fp.stat().st_mode)
        _require(mode == 0o444, f"Published file {fn} mode {oct(mode)} != 0o444")

    manifest = json.loads((pub_dir / "PUBLISH_MANIFEST.json").read_text(encoding="utf-8"))
    _require(manifest.get("status") == "PUBLISHED_0444_VERIFIED", "Bad manifest status")
    _require(sorted(manifest["files"].keys()) == expected_files[1:], "Manifest file keys mismatch")
    for fn in expected_files[1:]:
        fp = pub_dir / fn
        raw = fp.read_bytes()
        entry = manifest["files"][fn]
        _require(entry.get("mode") == "0444", f"Manifest mode mismatch on {fn}")
        _require(len(raw) == int(entry["size_bytes"]), f"Byte len mismatch on {fn}")
        _require(sha256_bytes(raw) == entry["sha256"], f"SHA mismatch on {fn}")

    sidecar = json.loads((pub_dir / "boltz2_9n9c_8013_ref_free_topology.json").read_text(encoding="utf-8"))
    audit = json.loads((pub_dir / "stage1b_9N9C_u_intrinsic_geom_audit.json").read_text(encoding="utf-8"))

    _require(
        audit["sidecar_binding"]["sidecar_sha256"] == manifest["files"]["boltz2_9n9c_8013_ref_free_topology.json"]["sha256"],
        "Audit sidecar_sha256 != disk sidecar SHA!",
    )

    # Standalone sidecar rebuild (reconstructs 14 tensors + atom_names_sha256 without Boltz2Featurizer!)
    rebuilt_shas = verify_sidecar_standalone_rebuild(sidecar, expected_shas=expected_stage1_lock_shas)
    if expected_stage1_lock_shas is not None:
        for k, v in expected_stage1_lock_shas.items():
            if k in rebuilt_shas:
                _require(rebuilt_shas[k] == v, f"Round-trip sidecar rebuild mismatch on {k}")

    # Verify technical gates & hard cardinalities (NO self-derivation!)
    tg = audit["technical_gates"]
    _require(all(bool(tg[k]) for k in ("G_TOPO", "G_REVERIFY_S1", "G_AUDIT_COMPLETENESS", "G_READONLY_INTEGRITY", "all_technical_gates_pass")), "Technical gates not all True")
    _require(list(audit["packet_ids"]) == list(expected_pids), f"Packet IDs {audit['packet_ids']} != expected {list(expected_pids)}")
    part_a = audit["part_a_legacy_fp32_reverification"]
    _require(int(part_a["n_unique_arm_coord_tensors"]) == int(expected_n_unique_groups), f"Unique group count mismatch: {part_a['n_unique_arm_coord_tensors']}")
    _require(int(part_a["n_l3_slots_verified"]) == 120 and int(part_a["n_w_self_slots_verified"]) == 40 and int(part_a["n_geom_arm_slots_verified"]) == 90, "Part A verified slot counts mismatch")

    slots_by_arm = audit["slots_by_arm"]
    exp_arm_keys = ["U", "B"] + [f"{pid}__{role}" for pid in expected_pids for role in ("C_A", "C_B", "W_A", "W_B")]
    _require(len(slots_by_arm) == expected_n_arms and set(slots_by_arm.keys()) == set(exp_arm_keys), f"Arm keys mismatch ({len(slots_by_arm)})")
    for ak, slist in slots_by_arm.items():
        _require(len(slist) == expected_n_samples, f"Arm {ak} slot len {len(slist)} != {expected_n_samples}")
        _require([int(r["sample_idx"]) for r in slist] == list(range(expected_n_samples)), f"Bad sample_idx order in {ak}")
        for r in slist:
            _require(r["intrinsic"]["undeterminables"]["unexpected_topology_parse_count"] == 0, f"Unexpected undeterminables in {ak}")

    # 3. Full summary re-aggregation check
    reagg = aggregate_stage1b_three_denominators(
        slots_by_arm=slots_by_arm,
        unique_group_members=part_a["unique_group_members"],
        pids=audit["packet_ids"],
    )
    ok_sum, msg_sum = _json_values_match(audit["part_b_summaries_three_denominators"], reagg, tol=1e-12, path="summaries")
    _require(ok_sum, f"Round-trip summary re-aggregation mismatch: {msg_sum}")

    # 4. Full `part_b_pr_pm2_localization` rebuild & exact match check!
    _require("part_b_pr_pm2_localization" in audit, "Missing part_b_pr_pm2_localization in audit JSON!")
    topo_arrs = _build_topo_arrays_from_sidecar(sidecar)
    rebuilt_pr_loc = rebuild_pr_pm2_localization_from_slots(
        slots_by_arm=slots_by_arm,
        arm_to_unique_group=part_a["arm_to_unique_group"],
        canonical_restraints_by_pid=part_a["canonical_restraints_by_pid"],
        pids=audit["packet_ids"],
        topo_arrays=topo_arrs,
    )
    ok_pr, msg_pr = _json_values_match(audit["part_b_pr_pm2_localization"], rebuilt_pr_loc, tol=1e-12, path="pr_pm2_localization")
    _require(ok_pr, f"Round-trip PR ±2 localization mismatch: {msg_pr}")

    # 5. Full `outliers_by_slot` rebuild & exact match check!
    _require("outliers_by_slot" in audit, "Missing outliers_by_slot in audit JSON!")
    rebuilt_outliers = rebuild_outliers_by_slot_from_slots(slots_by_arm, exp_arm_keys)
    ok_out, msg_out = _json_values_match(audit["outliers_by_slot"], rebuilt_outliers, tol=1e-12, path="outliers_by_slot")
    _require(ok_out, f"Round-trip outliers_by_slot mismatch: {msg_out}")

    return {
        "roundtrip_ok": True,
        "all_0444": True,
        "rebuilt_sidecar_tensor_count": len(rebuilt_shas),
        "n_arms": len(slots_by_arm),
        "n_unique_groups": int(part_a["n_unique_arm_coord_tensors"]),
        "pr_pm2_reverified": True,
        "outliers_reverified": True,
    }


# ---------------------------------------------------------------------------
# 7. Offline Pure-CPU Synthetic Verification Suite (T0–T8 + Negative/Rollback)
# ---------------------------------------------------------------------------

def _rodrigues_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _align_rigid_frame_proper(src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return proper SO(3) `(R, t)` minimizing `||src @ R.T + t - dst||` (`det(R)=+1`)."""
    sc = src_pts.mean(axis=0)
    dc = dst_pts.mean(axis=0)
    H = (src_pts - sc).T @ (dst_pts - dc)
    U, _, Vt = np.linalg.svd(H)
    d = float(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0]) @ U.T
    t = dc - sc @ R.T
    return R, t


def _build_clean_synthetic_polymer_coords(
    base_pkg: Mapping[str, Any],
    mol_dir: Path,
) -> np.ndarray:
    """Build a 100% physically clean FP64 coordinate fixture for the synthetic `20aa x 2 + 15nt` RNP:
    - Each residue uses its exact CCD `default_coords` placed by proper SO(3) rigid transforms (`0` intra bond/angle/chiral/ring error!).
    - Sequential protein residues connected with exact trans peptide `C(r)-N(r+1) = 1.329 A`, `omega = 180 deg`, ideal `CA-C-N` & `C-N-CA`.
    - Sequential RNA residues connected with exact `O3'(r)-P(r+1) = 1.607 A` & ideal `C3'-O3'-P` / `O3'-P-O5'` along a clean non-clashing helix/extended trace.
    - Chains 0, 1, 2 placed 45 A apart (`0` steric overlaps, true `d_min > 2.2 A`).
    """
    topo = base_pkg["runtime_topo"]
    sidecar = base_pkg["sidecar"]
    N = int(topo["n_valid_atoms"])
    present = sorted(set(t["res_name"] for t in sidecar["tokens"]))
    mols, _ = load_complete_local_ccd_molecules(mol_dir, present)
    stds = {rn: _extract_ccd_residue_standards(rn, mols[rn]) for rn in present}

    xyz = np.zeros((N, 3), dtype=np.float64)

    def _place_protein_chain(asym_id: int, origin_shift: np.ndarray) -> None:
        toks = [t for t in sidecar["tokens"] if int(t["asym_id"]) == asym_id]
        toks.sort(key=lambda t: int(t["res_idx_0b"]))
        prev_ca = prev_c = prev_o = None
        for idx, tok in enumerate(toks):
            rn = str(tok["res_name"])
            std = stds[rn]
            ref_xyz = std["default_coords"].copy()
            nm_to_loc = {nm: i for i, nm in enumerate(std["ref_atom_names"])}
            iN, iCA, iC, iO = nm_to_loc["N"], nm_to_loc["CA"], nm_to_loc["C"], nm_to_loc["O"]
            if idx == 0:
                # Orient first residue cleanly in XY plane at origin_shift
                # Shift N to origin, align N->CA along +x, C into +y half-plane
                v_x = ref_xyz[iCA] - ref_xyz[iN]
                v_x = v_x / np.linalg.norm(v_x)
                v_tmp = ref_xyz[iC] - ref_xyz[iCA]
                v_z = np.cross(v_x, v_tmp)
                v_z = v_z / np.linalg.norm(v_z)
                v_y = np.cross(v_z, v_x)
                R0 = np.vstack([v_x, v_y, v_z])  # rows = basis vectors -> maps to standard axes
                placed = (ref_xyz - ref_xyz[iN]) @ R0.T + origin_shift
            else:
                assert prev_ca is not None and prev_c is not None and prev_o is not None
                # Construct ideal N_next from prev (CA, C, O) in peptide plane
                e_ca_c = prev_c - prev_ca
                e_ca_c = e_ca_c / np.linalg.norm(e_ca_c)
                e_c_o = prev_o - prev_c
                e_c_o = e_c_o / np.linalg.norm(e_c_o)
                # Plane normal of (CA, C, O); N sits trans to O across CA-C at angle CA-C-N = 116.2 deg
                p_norm = np.cross(e_ca_c, e_c_o)
                p_norm = p_norm / np.linalg.norm(p_norm)
                in_plane_away_o = np.cross(p_norm, e_ca_c)  # points away from O? check sign:
                if float(np.dot(in_plane_away_o, e_c_o)) > 0.0:
                    in_plane_away_o = -in_plane_away_o
                # Angle between (CA->C) and (C->N) is 180 - 116.2 = 63.8 deg
                ang_fwd = math.radians(180.0 - INTER_PROT_ANGLES_DEG["CA-C-N"])
                u_c_n = math.cos(ang_fwd) * e_ca_c + math.sin(ang_fwd) * in_plane_away_o
                u_c_n = u_c_n / np.linalg.norm(u_c_n)
                pos_N = prev_c + IDEAL_PEPTIDE_CN_A * u_c_n

                # Trans omega = 180 deg -> CA_next lies in same plane on opposite side of C->N from CA_prev!
                c_n_ca_deg = INTER_PROT_ANGLES_DEG["C-N-CA_PRO"] if rn == "PRO" else INTER_PROT_ANGLES_DEG["C-N-CA_nonPRO"]
                in_plane_trans = -in_plane_away_o
                # Orthogonalize in_plane_trans to u_c_n
                in_plane_trans = in_plane_trans - float(np.dot(in_plane_trans, u_c_n)) * u_c_n
                in_plane_trans = in_plane_trans / np.linalg.norm(in_plane_trans)
                ang_ca = math.radians(180.0 - c_n_ca_deg)
                u_n_ca = math.cos(ang_ca) * u_c_n + math.sin(ang_ca) * in_plane_trans
                u_n_ca = u_n_ca / np.linalg.norm(u_n_ca)
                d_n_ca = float(np.linalg.norm(ref_xyz[iCA] - ref_xyz[iN]))
                pos_CA = pos_N + d_n_ca * u_n_ca

                # Pick virtual 3rd point to set clean extended psi/phi avoiding clashes (and for PRO set exact C-N-CD plane!)
                if rn == "PRO":
                    iCD = nm_to_loc["CD"]
                    # Place CD in the exact peptide plane on the cis-to-O side of C->N at angle 121.0 deg!
                    d_n_cd = float(np.linalg.norm(ref_xyz[iCD] - ref_xyz[iN]))
                    ang_cd = math.radians(180.0 - INTER_PROT_ANGLES_DEG["C-N-CD_PRO"])
                    u_n_cd = math.cos(ang_cd) * u_c_n - math.sin(ang_cd) * in_plane_trans
                    u_n_cd = u_n_cd / np.linalg.norm(u_n_cd)
                    pos_CD = pos_N + d_n_cd * u_n_cd
                    R, t = _align_rigid_frame_proper(ref_xyz[[iN, iCA, iCD]], np.vstack([pos_N, pos_CA, pos_CD]))
                    placed = ref_xyz @ R.T + t
                else:
                    # Align (N, CA) and orient C so phi ~ -120 deg (beta extended, well inside Rama box & zero clash!)
                    src_u1 = ref_xyz[iCA] - ref_xyz[iN]
                    src_u1 = src_u1 / np.linalg.norm(src_u1)
                    src_c = ref_xyz[iC] - ref_xyz[iCA]
                    src_u2 = src_c - float(np.dot(src_c, src_u1)) * src_u1
                    src_u2 = src_u2 / np.linalg.norm(src_u2)
                    src_u3 = np.cross(src_u1, src_u2)

                    # Orient CA->C monotonically forward along +x (projected orthogonal to u_n_ca) to prevent helical curling!
                    fwd_x = np.array([1.0, 0.15 * ((-1.0) ** idx), 0.0], dtype=np.float64)
                    tgt_u2 = fwd_x - float(np.dot(fwd_x, u_n_ca)) * u_n_ca
                    if float(np.linalg.norm(tgt_u2)) < 1e-3:
                        fwd_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                        tgt_u2 = fwd_x - float(np.dot(fwd_x, u_n_ca)) * u_n_ca
                    tgt_u2 = tgt_u2 / np.linalg.norm(tgt_u2)
                    tgt_u3 = np.cross(u_n_ca, tgt_u2)
                    B_src = np.vstack([src_u1, src_u2, src_u3])
                    B_tgt = np.vstack([u_n_ca, tgt_u2, tgt_u3])
                    R = B_tgt.T @ B_src
                    placed = (ref_xyz - ref_xyz[iN]) @ R.T + pos_N

            a0, an = int(tok["atom_start"]), int(tok["atom_num"])
            xyz[a0 : a0 + an] = placed
            prev_ca, prev_c, prev_o = placed[iCA], placed[iC], placed[iO]

    def _place_rna_chain(asym_id: int, origin_shift: np.ndarray) -> None:
        toks = [t for t in sidecar["tokens"] if int(t["asym_id"]) == asym_id]
        toks.sort(key=lambda t: int(t["res_idx_0b"]))
        prev_c3 = prev_o3 = None
        for idx, tok in enumerate(toks):
            rn = str(tok["res_name"])
            std = stds[rn]
            ref_xyz = std["default_coords"].copy()
            nm_to_loc = {nm: i for i, nm in enumerate(std["ref_atom_names"])}
            iP, iO5, iC3, iO3 = nm_to_loc["P"], nm_to_loc["O5'"], nm_to_loc["C3'"], nm_to_loc["O3'"]
            iOP1, iOP2 = nm_to_loc["OP1"], nm_to_loc["OP2"]
            if idx == 0:
                # Orient P -> O3' along +x cleanly
                v_x = ref_xyz[iO3] - ref_xyz[iP]
                v_x = v_x / np.linalg.norm(v_x)
                v_tmp = ref_xyz[iC3] - ref_xyz[iP]
                v_z = np.cross(v_x, v_tmp)
                v_z = v_z / np.linalg.norm(v_z)
                v_y = np.cross(v_z, v_x)
                R0 = np.vstack([v_x, v_y, v_z])
                placed = (ref_xyz - ref_xyz[iP]) @ R0.T + origin_shift
            else:
                assert prev_c3 is not None and prev_o3 is not None
                # Place P_next at exact 1.607 A from prev_o3 with exact C3'-O3'-P = 119.7 deg!
                u_c3_o3 = prev_o3 - prev_c3
                u_c3_o3 = u_c3_o3 / np.linalg.norm(u_c3_o3)
                # Pick perpendicular direction slowly twisting along +x/+y/+z to keep RNA extended & clash-free
                ref_up = np.array([0.0, math.cos(0.45 * idx), math.sin(0.45 * idx)], dtype=np.float64)
                perp = ref_up - float(np.dot(ref_up, u_c3_o3)) * u_c3_o3
                if float(np.linalg.norm(perp)) < 1e-3:
                    ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    perp = ref_up - float(np.dot(ref_up, u_c3_o3)) * u_c3_o3
                perp = perp / np.linalg.norm(perp)
                ang_o3p = math.radians(180.0 - INTER_RNA_ANGLES_DEG["C3'-O3'-P"])
                u_o3_p = math.cos(ang_o3p) * u_c3_o3 + math.sin(ang_o3p) * perp
                u_o3_p = u_o3_p / np.linalg.norm(u_o3_p)
                pos_P = prev_o3 + IDEAL_RNA_O3P_A * u_o3_p

                # In ref_xyz, P has 3 bonded atoms (O5', OP1, OP2); the 4th tetrahedral ray away from their mean
                # points along where O3'_prev attaches! Align that 4th tetrahedral ray to (-u_o3_p)!
                d1 = (ref_xyz[iO5] - ref_xyz[iP]) / np.linalg.norm(ref_xyz[iO5] - ref_xyz[iP])
                d2 = (ref_xyz[iOP1] - ref_xyz[iP]) / np.linalg.norm(ref_xyz[iOP1] - ref_xyz[iP])
                d3 = (ref_xyz[iOP2] - ref_xyz[iP]) / np.linalg.norm(ref_xyz[iOP2] - ref_xyz[iP])
                u_4th = -(d1 + d2 + d3)
                u_4th = u_4th / np.linalg.norm(u_4th)
                # Build orthonormal basis (u_4th, perp_O5, cross) and map u_4th -> (-u_o3_p)
                s_u1 = u_4th
                s_u2 = d1 - float(np.dot(d1, s_u1)) * s_u1
                s_u2 = s_u2 / np.linalg.norm(s_u2)
                s_u3 = np.cross(s_u1, s_u2)

                t_u1 = -u_o3_p
                # Orient O5' forward along (+x) projected orthogonal to t_u1 to keep RNA smoothly extended!
                fwd_hint = np.array([1.0, 0.25 * math.sin(0.6 * idx), 0.25 * math.cos(0.6 * idx)], dtype=np.float64)
                t_u2 = fwd_hint - float(np.dot(fwd_hint, t_u1)) * t_u1
                if float(np.linalg.norm(t_u2)) < 1e-3:
                    fwd_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    t_u2 = fwd_hint - float(np.dot(fwd_hint, t_u1)) * t_u1
                t_u2 = t_u2 / np.linalg.norm(t_u2)
                t_u3 = np.cross(t_u1, t_u2)

                R = np.vstack([t_u1, t_u2, t_u3]).T @ np.vstack([s_u1, s_u2, s_u3])
                placed = (ref_xyz - ref_xyz[iP]) @ R.T + pos_P

            a0, an = int(tok["atom_start"]), int(tok["atom_num"])
            xyz[a0 : a0 + an] = placed
            prev_c3, prev_o3 = placed[iC3], placed[iO3]

    _place_protein_chain(0, np.array([0.0, 0.0, 0.0], dtype=np.float64))
    _place_protein_chain(1, np.array([0.0, 45.0, 0.0], dtype=np.float64))
    _place_rna_chain(2, np.array([0.0, 0.0, 45.0], dtype=np.float64))
    return xyz


def _expect_raises(
    fn: Callable[[], Any],
    label: str,
    *,
    expect_substr: Optional[str] = None,
    redact_path: Optional[Path] = None,
) -> Dict[str, Any]:
    try:
        fn()
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if expect_substr is not None and expect_substr not in msg:
            raise RuntimeError(f"Negative test `{label}` raised wrong error! expected `{expect_substr}` in `{msg}`")
        if redact_path is not None:
            msg = msg.replace(str(redact_path), "<TMPDIR>")
        return {"label": label, "rejected": True, "error": msg[:260]}
    raise RuntimeError(f"Negative test `{label}` FAILED to raise an exception!")


def _build_synthetic_stage1_bundle(
    bundle_dir: Path,
    *,
    base_pkg: Mapping[str, Any],
    base_xyz: np.ndarray,
    packets_by_id: Mapping[str, Mapping[str, Any]],
    w_restraints_by_id: Mapping[str, List[Dict[str, Any]]],
    pids: Sequence[str],
    S: int = 5,
) -> Dict[str, str]:
    """Build a valid mini synthetic Stage-1 0444 bundle (`18 + 1` arms, `pkt_06 W == pkt_01 C`,
    exact Legacy FP32 slot values) for T8 end-to-end verification and semantic tamper tests.
    """
    topo = base_pkg["runtime_topo"]
    N_valid = int(topo["n_valid_atoms"])
    A_pad = int(topo["a_pad"])
    arm_keys = ["U", "B"] + [f"{pid}__{role}" for pid in pids for role in ("C_A", "C_B", "W_A", "W_B")]

    rng = np.random.default_rng(2026122999)
    raw_coords: Dict[str, torch.Tensor] = {}
    for ak in arm_keys:
        if ak == f"{pids[-1]}__W_A":
            raw_coords[ak] = raw_coords[f"{pids[0]}__C_A"].clone()
            continue
        if ak == f"{pids[-1]}__W_B":
            raw_coords[ak] = raw_coords[f"{pids[0]}__C_B"].clone()
            continue
        arr = np.zeros((S, A_pad, 3), dtype=np.float32)
        for s in range(S):
            # Apply small clean rigid-chain shift per arm/sample (preserves clean geometry!)
            xyz_s = base_xyz.copy()
            shift_rna = rng.normal(0.0, 0.35, size=(3,))
            if "__C_" in ak:
                shift_rna += np.array([0.0, 0.0, -4.0])
            elif "__W_" in ak:
                shift_rna += np.array([0.0, 0.0, 2.0])
            xyz_s[topo["atom_is_r_np"]] += shift_rna
            arr[s, :N_valid, :] = xyz_s.astype(np.float32)
        raw_coords[ak] = torch.from_numpy(arr)

    r2_dict = {R2_REPEAT_DICT_KEY: raw_coords[R2_REPEAT_ARM_KEY].clone()}

    # Compute exact Stage-1 v2 FP32 L3 slots (HUBER_DELTA_A = 4.0, canonical sorted C restraints!)
    x_u32 = raw_coords["U"][:, :N_valid, :].numpy().astype(np.float32)
    x_b32 = raw_coords["B"][:, :N_valid, :].numpy().astype(np.float32)
    sn_u = [same_type_nonlocal_pair_set(x_u32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], topo["atom_asym_np"], topo["atom_res_np"], atom_names=topo["atom_names"], cutoff=1.5) for s in range(S)]
    pr_u = [protein_rna_close_pair_set_typed(x_u32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=1.5) for s in range(S)]
    cbb = topo["chain_bb_atoms_np"]

    geom_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for ak in arm_keys:
        xa32 = raw_coords[ak][:, :N_valid, :].numpy().astype(np.float32)
        glist = []
        for s in range(S):
            pc = {str(cid): proper_kabsch_rmsd_np(xa32[s][cbb[cid]], x_u32[s][cbb[cid]]) for cid in (0, 1, 2)}
            sn_a = same_type_nonlocal_pair_set(xa32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], topo["atom_asym_np"], topo["atom_res_np"], atom_names=topo["atom_names"], cutoff=1.5)
            pr_a = protein_rna_close_pair_set_typed(xa32[s], topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=1.5)
            glist.append({
                "sample_idx": s,
                "per_chain_bb_rmsd_vs_U": pc,
                "mean_chain_bb_rmsd_vs_U": float(np.mean(list(pc.values()))),
                "global_valid_atom_rmsd_vs_U": proper_kabsch_rmsd_np(xa32[s], x_u32[s]),
                "global_valid_atom_rmsd_vs_B": proper_kabsch_rmsd_np(xa32[s], x_b32[s]),
                "sn_lt15_total": len(sn_a),
                "sn_lt15_added_vs_U": len(sn_a - sn_u[s]),
                "pr_lt15_total": len(pr_a),
                "pr_lt15_added_vs_U": len(pr_a - pr_u[s]),
            })
        geom_by_arm[ak] = glist

    ent_lens = {0: int(topo["prot_len"]), 1: int(topo["rna_len"])}
    c_sorted_by_pid = {pid: canonicalize_and_sort_restraints(packets_by_id[pid]["restraints"], entity_lengths=ent_lens) for pid in pids}
    w_sorted_by_pid = {pid: canonicalize_and_sort_restraints(w_restraints_by_id[pid], entity_lengths=ent_lens) for pid in pids}

    l3_slots_raw: Dict[str, Dict[str, List[Dict[str, Any]]]] = {role: {} for role in ALL_ROLES}
    for pid in pids:
        ev_C = build_packet_restraint_evaluators(c_sorted_by_pid[pid], topo, denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
        ev_W = build_packet_restraint_evaluators(w_sorted_by_pid[pid], topo, denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
        for role in ALL_ROLES:
            ak = role if role in ("U", "B") else f"{pid}__{role}"
            xt = raw_coords[ak][:, :N_valid, :].to(torch.float32)
            xn = xt.numpy()
            with torch.no_grad():
                r_ca = ev_C["pot_ca_c1"].evaluate(xt)
                r_rep = ev_C["pot_rep"].evaluate(xt)
                r_cA = ev_C["pot_copyA"].evaluate(xt)
                r_cB = ev_C["pot_copyB"].evaluate(xt)
                r_ws = ev_W["pot_ca_c1"].evaluate(xt) if role in ("W_A", "W_B") else None
            rows = []
            for s in range(S):
                hm_l, hm_s = eval_heavy_atom_min_dist_huber_typed(xn[s], ev_C["heavy_specs"], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
                k_r = int(ev_C["pot_ca_c1"].num_restraints)
                row: Dict[str, Any] = {
                    "sample_idx": s,
                    "loss_ca_c1_C": float(r_ca["loss_per_sample"][s].item()),
                    "sat_ca_c1_C": int(k_r - int(r_ca["n_active"][s].item())),
                    "loss_rep_C": float(r_rep["loss_per_sample"][s].item()),
                    "sat_rep_C": int(k_r - int(r_rep["n_active"][s].item())),
                    "loss_heavy_min_C": float(hm_l),
                    "sat_heavy_min_C": int(hm_s),
                    "loss_copyA_only_C": float(r_cA["loss_per_sample"][s].item()),
                    "loss_copyB_only_C": float(r_cB["loss_per_sample"][s].item()),
                    "geom": dict(geom_by_arm[ak][s]),
                }
                if r_ws is not None:
                    row["loss_ca_c1_W_self"] = float(r_ws["loss_per_sample"][s].item())
                    row["sat_ca_c1_W_self"] = int(int(ev_W["pot_ca_c1"].num_restraints) - int(r_ws["n_active"][s].item()))
                rows.append(row)
            l3_slots_raw[role][pid] = rows

    lock_obj = {
        "schema": "synthetic_stage1_lock_v2_exact_prod_format",
        "verdict": "STOP_AT_BLIND_DIAGNOSTIC",
        "packet_ids": list(pids),
        "topology": {
            "n_valid_tokens": int(topo["n_valid_tokens"]),
            "t_pad": int(topo["t_pad"]),
            "n_valid_atoms": int(topo["n_valid_atoms"]),
            "a_pad": int(topo["a_pad"]),
            "atom_names_sha256": topo["atom_names_sha256"],
        },
        "shared_feats_base_shas": dict(base_pkg["shared_shas"]),
        "shared_feats_base_digest": base_pkg["shared_digest"],
        "coord_bundle_audit": {
            "formal_coord_shas": {ak: sha256_tensor(raw_coords[ak]) for ak in arm_keys},
            "r2_repeat_coord_shas": {R2_REPEAT_DICT_KEY: sha256_tensor(r2_dict[R2_REPEAT_DICT_KEY])},
        },
        "mismatch_w_audits": {
            pid: {"c_sorted_restraints": c_sorted_by_pid[pid], "w_restraints": w_sorted_by_pid[pid]} for pid in pids
        },
        "l3_slots_raw": l3_slots_raw,
    }

    bundle_dir.mkdir(parents=True, exist_ok=False)
    lock_p = bundle_dir / "stage1_9N9C_u_boltz2_blind_lock.json"
    raw_p = bundle_dir / "stage1_9N9C_u_boltz2_raw_coords.pt"
    r2_p = bundle_dir / "r2_repeat_excluded_coords.pt"
    man_p = bundle_dir / "PUBLISH_MANIFEST.json"

    lock_p.write_text(strict_json_dumps(lock_obj), encoding="utf-8")
    torch.save(raw_coords, str(raw_p))
    torch.save(r2_dict, str(r2_p))
    man_obj = {
        "status": "PUBLISHED_0444_VERIFIED",
        "files": {
            lock_p.name: {"mode": "0444", "size_bytes": lock_p.stat().st_size, "sha256": sha256_file(lock_p)},
            raw_p.name: {"mode": "0444", "size_bytes": raw_p.stat().st_size, "sha256": sha256_file(raw_p)},
            r2_p.name: {"mode": "0444", "size_bytes": r2_p.stat().st_size, "sha256": sha256_file(r2_p)},
        },
    }
    man_p.write_text(strict_json_dumps(man_obj), encoding="utf-8")
    shas = {}
    for fp in (man_p, lock_p, raw_p, r2_p):
        os.chmod(str(fp), 0o444)
        shas[fp.name] = sha256_file(fp)
    return shas


def _clone_and_tamper_synthetic_bundle(
    src_dir: Path,
    dst_dir: Path,
    *,
    mutate_lock_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    mutate_raw_coords_fn: Optional[Callable[[Dict[str, torch.Tensor]], None]] = None,
    replace_r2_obj_fn: Optional[Callable[[Any], Any]] = None,
    rehash_manifest: bool = True,
) -> Dict[str, str]:
    """Clone synthetic Stage-1 bundle, apply exact targeted tamper, optionally re-hash outer
    manifest (exact `mode/size_bytes/sha256` format) so semantic gates are provably exercised!
    """
    dst_dir.mkdir(parents=True, exist_ok=False)
    for fn in ("stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt", "PUBLISH_MANIFEST.json"):
        shutil.copy2(str(src_dir / fn), str(dst_dir / fn))
        os.chmod(str(dst_dir / fn), 0o644)

    lock_p = dst_dir / "stage1_9N9C_u_boltz2_blind_lock.json"
    raw_p = dst_dir / "stage1_9N9C_u_boltz2_raw_coords.pt"
    r2_p = dst_dir / "r2_repeat_excluded_coords.pt"
    man_p = dst_dir / "PUBLISH_MANIFEST.json"

    if mutate_raw_coords_fn is not None:
        rc = torch.load(str(raw_p), map_location="cpu", weights_only=True)
        mutate_raw_coords_fn(rc)
        torch.save(rc, str(raw_p))

    if replace_r2_obj_fn is not None:
        r2_o = torch.load(str(r2_p), map_location="cpu", weights_only=True)
        torch.save(replace_r2_obj_fn(r2_o), str(r2_p))

    if mutate_lock_fn is not None:
        lk = json.loads(lock_p.read_text(encoding="utf-8"))
        mutate_lock_fn(lk)
        lock_p.write_text(strict_json_dumps(lk), encoding="utf-8")

    if rehash_manifest:
        man_obj = {
            "status": "PUBLISHED_0444_VERIFIED",
            "files": {
                lock_p.name: {"mode": "0444", "size_bytes": lock_p.stat().st_size, "sha256": sha256_file(lock_p)},
                raw_p.name: {"mode": "0444", "size_bytes": raw_p.stat().st_size, "sha256": sha256_file(raw_p)},
                r2_p.name: {"mode": "0444", "size_bytes": r2_p.stat().st_size, "sha256": sha256_file(r2_p)},
            },
        }
        man_p.write_text(strict_json_dumps(man_obj), encoding="utf-8")

    shas = {}
    for fp in (man_p, lock_p, raw_p, r2_p):
        os.chmod(str(fp), 0o444)
        shas[fp.name] = sha256_file(fp)
    return shas


def run_offline_cpu_smoke_test(smoke_out: Path) -> Dict[str, Any]:
    """Full Pre-Lock v2 offline pure-CPU synthetic verification suite (T0–T8 + negative/rollback).
    Touches ZERO real 9N9C inputs/MSA/blind lock/coordinates/weights/GPU/sealed/reference!
    Deterministic & byte-identical across independent `nobody` invocations.
    """
    _reject_optimized_mode()
    _require_nobody_uid()
    _verify_network_blocked()
    _require(not smoke_out.exists(), f"Refusing to overwrite existing smoke output: {smoke_out}")

    # Verify Pre-Lock v2 + read-only ops anchors
    _require(PRELOCK_S1B_V2_PATH.exists() and sha256_file(PRELOCK_S1B_V2_PATH) == EXPECTED_PRELOCK_S1B_V2_SHA256, "Pre-Lock v2 SHA mismatch")
    _require(sha256_file(C2B / "sparse_dist_ops.py") == EXPECTED_REAL_ANCHORS["ops_sha256"], "sparse_dist_ops SHA mismatch")
    _require(sha256_file(C2A / "local_em_ops.py") == EXPECTED_REAL_ANCHORS["local_em_ops_sha256"], "local_em_ops SHA mismatch")

    syn_prot_seq = "ACDEFGHIKLMNPQRWSTVYACACAC"  # All 20 standard AAs + 4 non-adjacent CYS (1, 21, 23, 25); PRO at 12, GLY at 5, PHE at 4, GLU at 3, TYR at 19
    syn_rna_seq = "ACGUACGUACGUACG"              # All 4 standard RNA nucleotides, length 15 (covers L=5,9,15 & L=25,45 undefined!)

    results: Dict[str, Any] = {}
    neg_tests: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="stage1b_syn_") as td_str:
        td = Path(td_str)
        a3m_p = td / "syn_prot.a3m"
        a3m_p.write_text(f">q\n{syn_prot_seq}\n>h1\n{syn_prot_seq}\n", encoding="utf-8")

        # --- T0: Full 24x10=240 CCD Audit, Clean Baseline, Per-Token matching_conf_ids & Sidecar Rebuild ---
        base_pkg = build_boltz2_offline_ref_free_topology(
            name="syn_26aa_15nt",
            prot_seq=syn_prot_seq,
            rna_seq=syn_rna_seq,
            prot_a3m_path=a3m_p,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            a3m_parse_max_seqs=64,
            featurizer_max_seqs=64,
        )
        topo = base_pkg["runtime_topo"]
        sidecar = base_pkg["sidecar"]
        gidx = _precompute_fast_geom_index(topo)

        # Verify ALL 24 canonical residues x 10 conformers = 240 audited, per-token matching_conf_ids stored, ALL 9 ring types
        _require(len(sidecar["ccd_reference_policy"]["ccd_mol_pkl_shas"]) == 24, "Expected all 24 canonical CCD residues")
        rp_audit = sidecar["ccd_reference_policy"]["ref_pos_conformer_consistency_audit"]
        _require(rp_audit["n_ccd_canonical_residues_audited"] == 24 and rp_audit["n_ccd_canonical_conformers_audited"] == 240, "Expected 24x10 CCD audit")
        _require(len(rp_audit["matching_conf_ids_per_token"]) == topo["n_valid_tokens"], "Missing per-token matching_conf_ids")
        ring_kinds_present = sorted(set(r["ring_kind"] for r in topo["piercing_rings"]))
        _require(ring_kinds_present == sorted(RING_POLYGON_SPECS.keys()), f"Missing ring kinds: {ring_kinds_present}")
        _require(sidecar["counts"]["n_nonfirst_pro"] == 2, f"Expected 2 non-first PROs, got {sidecar['counts']['n_nonfirst_pro']}")
        _require(sidecar["counts"]["n_inter_prot_angles"] == 3 * (2 * (len(syn_prot_seq) - 1)) + 2, "PRO inter_prot angle count wrong")
        _require(sidecar["counts"]["n_inter_rna_angles"] == 4 * (len(syn_rna_seq) - 1), "inter_rna angle count wrong")
        rebuilt_shas = verify_sidecar_standalone_rebuild(sidecar)

        # T0b: Independent Huber delta=4.0 hand calculation (5 restraints, excess=6.0 A -> exact 16.0 A^2, NOT 5.5!)
        hc_xyz = np.zeros((10, 3), dtype=np.float64)
        for k_hc in range(5):
            hc_xyz[k_hc] = [0.0, float(k_hc) * 10.0, 0.0]
            hc_xyz[5 + k_hc] = [24.0, float(k_hc) * 10.0, 0.0]  # d = 24.0 A -> excess = 6.0 A > delta=4.0
        hc_restraints = [CopySymmetricRestraint((k_hc,), (5 + k_hc,), D_UPPER_A, 1.0, f"hc{k_hc}") for k_hc in range(5)]
        hc_pot = CopySymmetricDistancePotential(hc_restraints, kind="huber", huber_delta_A=HUBER_DELTA_A, denom_k=DENOM_K)
        with torch.no_grad():
            hc_ev32 = hc_pot.evaluate(torch.from_numpy(hc_xyz[None].astype(np.float32)))
        hc_l32 = float(hc_ev32["loss_per_sample"][0].item())
        hc_l64, hc_s64 = eval_copy_sym_huber_fp64(hc_xyz, [((k_hc,), (5 + k_hc,), D_UPPER_A, 1.0) for k_hc in range(5)], denom_k=DENOM_K, huber_delta_A=HUBER_DELTA_A)
        _require(abs(hc_l32 - 16.0) <= 1e-5 and abs(hc_l64 - 16.0) <= 1e-12 and hc_s64 == 0, f"T0b Huber delta=4 hand calc failed: f32={hc_l32}, f64={hc_l64}")
        results["T0b_huber_delta4_hand_calc"] = {"pass": True, "delta_A": HUBER_DELTA_A, "excess_A": 6.0, "expected_A2": 16.0, "calc_f32_A2": hc_l32, "calc_f64_A2": hc_l64}

        # Build clean baseline coordinates & assert ZERO defects!
        clean_xyz = _build_clean_synthetic_polymer_coords(base_pkg, BOLTZ_MOLS_DIR)
        clean_intr = eval_single_structure_intrinsic_geom_fp64(clean_xyz, topo, gidx)
        _require(clean_intr["family1_bonds_angles_continuity"]["chain_breaks_total"] == 0, "Clean fixture had chain break!")
        _require(sum(v["gt_0p15"] for v in clean_intr["family1_bonds_angles_continuity"]["bonds_by_class"].values()) == 0, "Clean fixture had bond err!")
        _require(sum(v["gt_15deg"] for v in clean_intr["family1_bonds_angles_continuity"]["angles_by_class"].values()) == 0, "Clean fixture had angle err!")
        _require(clean_intr["family2_chirality"]["total_flips"] == 0 and clean_intr["family2_chirality"]["total_flat_abs"] == 0, "Clean fixture had chiral defect!")
        _require(sum(v["nonplanar_max_oop_gt_0p15"] for v in clean_intr["family3_planarity_and_omega"]["ring_planarity_by_group"].values()) == 0, "Clean fixture nonplanar!")
        _require(clean_intr["family3_planarity_and_omega"]["omega"]["cis_nonpro"] == 0 and clean_intr["family3_planarity_and_omega"]["omega"]["cis_prepro"] == 0 and clean_intr["family3_planarity_and_omega"]["omega"]["twisted_all"] == 0, "Clean fixture bad omega!")
        _require(clean_intr["family4_ring_piercings"]["primary_total"] == 0 and clean_intr["family4_ring_piercings"]["aux_same_chain_adj_zero_shared"] == 0, "Clean fixture piercing!")
        _require(clean_intr["family5_steric_spectrum"]["total_non1213_lt_1p5_raw"] == 0, "Clean fixture <1.5 overlap!")
        _require(clean_intr["family5_steric_spectrum"]["PR"]["d_min_A"] > 20.0, "Clean fixture PR true d_min should exceed 20 A!")
        _require(clean_intr["undeterminables"]["unexpected_topology_parse_count"] == 0 and clean_intr["undeterminables"]["coordinate_degeneracy_total"] == 0, "Clean fixture undeterminables!")
        # Verify Family 6B full COM, eta/theta, phi/psi & rama boxes present!
        f6b_c = clean_intr["family6b_intrinsic_order"]
        _require(len(f6b_c["chain_shape"]["0"]["com_heavy_A"]) == 3 and len(f6b_c["rna_eta_by_res_deg"]) == len(syn_rna_seq) - 2 and len(f6b_c["rna_theta_by_res_deg"]) == len(syn_rna_seq) - 1, "Missing Family 6B fields!")
        _require("boxes_deg" in f6b_c["custom_coarse_rama_proxy"] and f6b_c["rna_paired_eta_theta_excluded_theta_0_deg"] is not None, "Missing Rama boxes or theta_0 exclusion!")
        results["T0_full_24ccd_clean_baseline_and_sidecar"] = {
            "pass": True,
            "n_ccd_residues": 24,
            "n_ccd_conformers_audited": 240,
            "n_valid_tokens": topo["n_valid_tokens"],
            "n_valid_atoms": topo["n_valid_atoms"],
            "a_pad": topo["a_pad"],
            "n_ring_kinds_verified": len(ring_kinds_present),
            "n_inter_prot_angles": sidecar["counts"]["n_inter_prot_angles"],
            "n_inter_rna_angles": sidecar["counts"]["n_inter_rna_angles"],
            "max_bond_residual_A": rp_audit["max_bond_residual_A"],
            "max_pairwise_dist_residual_A": rp_audit["max_pairwise_dist_residual_A"],
            "matching_conformer_multiplicity_hist": rp_audit["matching_conformer_multiplicity_hist"],
            "n_tokens_with_matching_conf_ids": len(rp_audit["matching_conf_ids_per_token"]),
            "n_rebuilt_sidecar_shas": len(rebuilt_shas),
            "clean_pr_true_dmin_A": round(clean_intr["family5_steric_spectrum"]["PR"]["d_min_A"], 4),
        }

        res_maps = topo["res_atom_maps"]

        # --- T1: Isolated Chain Breaks (Rigid Suffix Translation -> ZERO collateral intra corruption!) ---
        x_t1 = clean_xyz.copy()
        # Shift protein chain 0 r>=5 along C(4)->N(5) by +3.0 A
        u_cn = x_t1[res_maps[(0, 5)]["N"]] - x_t1[res_maps[(0, 4)]["C"]]
        u_cn = u_cn / np.linalg.norm(u_cn)
        m_p0_suf = (topo["atom_asym_np"] == 0) & (topo["atom_res_np"] >= 5)
        x_t1[m_p0_suf] += 3.0 * u_cn
        # Shift RNA chain 2 r>=5 along O3'(4)->P(5) by +3.0 A
        u_op = x_t1[res_maps[(2, 5)]["P"]] - x_t1[res_maps[(2, 4)]["O3'"]]
        u_op = u_op / np.linalg.norm(u_op)
        m_r_suf = (topo["atom_asym_np"] == 2) & (topo["atom_res_np"] >= 5)
        x_t1[m_r_suf] += 3.0 * u_op
        r_t1 = eval_single_structure_intrinsic_geom_fp64(x_t1, topo, gidx)
        f1_t1 = r_t1["family1_bonds_angles_continuity"]
        _require(f1_t1["chain_breaks_prot_CN"] == 1 and f1_t1["chain_breaks_rna_O3P"] == 1, f"T1 breaks wrong: {f1_t1}")
        _require(f1_t1["bonds_by_class"]["intra_prot"]["gt_0p15"] == 0 and f1_t1["bonds_by_class"]["intra_rna"]["gt_0p15"] == 0, "T1 collateral intra bond err!")
        _require(r_t1["family2_chirality"]["total_flips"] == 0, "T1 collateral chiral flip!")
        results["T1_isolated_chain_breaks"] = {"pass": True, "prot_CN_breaks": 1, "rna_O3P_breaks": 1, "collateral_intra_bond_errs": 0}

        # --- T2: Isolated Intra-Residue Bond (+0.50 A), Angle (+35 deg), & PRO C-N-CD Angle ---
        # T2a: Stretch leaf bond ALA 0 CA-CB by +0.50 A along CA->CB ray (0 angle errors!)
        x_t2a = clean_xyz.copy()
        ia_ca, ia_cb = res_maps[(0, 0)]["CA"], res_maps[(0, 0)]["CB"]
        u_cb = x_t2a[ia_cb] - x_t2a[ia_ca]
        u_cb = u_cb / np.linalg.norm(u_cb)
        x_t2a[ia_cb] += 0.50 * u_cb
        r_t2a = eval_single_structure_intrinsic_geom_fp64(x_t2a, topo, gidx)
        _require(r_t2a["family1_bonds_angles_continuity"]["bonds_by_class"]["intra_prot"]["gt_0p30"] == 1, "T2a bond err != 1")
        _require(sum(v["gt_15deg"] for v in r_t2a["family1_bonds_angles_continuity"]["angles_by_class"].values()) == 0, "T2a collateral angle err!")

        # T2b: Rotate leaf ALA 0 CB by +35 deg keeping CA-CB length fixed (0 bond errors!)
        x_t2b = clean_xyz.copy()
        ia_n = res_maps[(0, 0)]["N"]
        v_ca_n = x_t2b[ia_n] - x_t2b[ia_ca]
        v_ca_cb = x_t2b[ia_cb] - x_t2b[ia_ca]
        rot_ax = np.cross(v_ca_n, v_ca_cb)
        x_t2b[ia_cb] = x_t2b[ia_ca] + (_rodrigues_rot(rot_ax, math.radians(35.0)) @ v_ca_cb)
        r_t2b = eval_single_structure_intrinsic_geom_fp64(x_t2b, topo, gidx)
        _require(sum(v["gt_0p15"] for v in r_t2b["family1_bonds_angles_continuity"]["bonds_by_class"].values()) == 0, "T2b collateral bond err!")
        _require(r_t2b["family1_bonds_angles_continuity"]["angles_by_class"]["intra_prot"]["gt_30deg"] >= 1, "T2b angle err < 1")

        # T2c: Distort PRO 12 C(11)-N(12)-CD(12) by rotating PRO 12 CD by +35 deg around N(12) perpendicular to C(11)-N(12)-CD(12)
        x_t2c = clean_xyz.copy()
        ip_c11, ip_n12, ip_cd12 = res_maps[(0, 11)]["C"], res_maps[(0, 12)]["N"], res_maps[(0, 12)]["CD"]
        vc = x_t2c[ip_c11] - x_t2c[ip_n12]
        vd = x_t2c[ip_cd12] - x_t2c[ip_n12]
        ax_p = np.cross(vc, vd)
        x_t2c[ip_cd12] = x_t2c[ip_n12] + (_rodrigues_rot(ax_p, math.radians(35.0)) @ vd)
        r_t2c = eval_single_structure_intrinsic_geom_fp64(x_t2c, topo, gidx)
        pro_ang_hits = [it for it in r_t2c["outlier_flags"]["angle_err_gt_30deg"]["items"] if it["kind"] == "inter_prot" and ip_cd12 in it["atoms"]]
        _require(len(pro_ang_hits) == 1, f"T2c PRO C-N-CD angle not detected! hits={pro_ang_hits}")
        results["T2_bond_angle_and_pro_cncd"] = {
            "pass": True, "t2a_bond_gt030": 1, "t2b_angle_gt30": r_t2b["family1_bonds_angles_continuity"]["angles_by_class"]["intra_prot"]["gt_30deg"],
            "t2c_pro_cncd_err_deg": round(pro_ang_hits[0]["abs_err_deg"], 3),
        }

        # --- T3: Isolated Chirality Inversion, Flat Abs, Flat Rel, Near-Zero Unreliable Sign ---
        x_t3 = clean_xyz.copy()
        # Reflect ALA 0 CB across plane (CA, N, C)
        p_ca, p_n, p_c, p_cb = x_t3[ia_ca], x_t3[ia_n], x_t3[res_maps[(0, 0)]["C"]], x_t3[ia_cb]
        n_pl = np.cross(p_n - p_ca, p_c - p_ca)
        n_pl = n_pl / np.linalg.norm(n_pl)
        x_t3[ia_cb] = p_cb - 2.0 * float(np.dot(p_cb - p_ca, n_pl)) * n_pl
        # Reflect RNA 0 N9 across plane (C1', O4', C2')
        r0 = res_maps[(2, 0)]
        p1, p2, p3, p4 = x_t3[r0["C1'"]], x_t3[r0["O4'"]], x_t3[r0["C2'"]], x_t3[r0["N9"]]
        nr = np.cross(p2 - p1, p3 - p1)
        nr = nr / np.linalg.norm(nr)
        x_t3[r0["N9"]] = p4 - 2.0 * float(np.dot(p4 - p1, nr)) * nr
        # Flatten RNA 1 C2' center (`O2'` placed 0.01 A off plane (C2', C1', C3')) -> flat_abs & flat_rel
        r1 = res_maps[(2, 1)]
        q1, q2, q3, q4 = x_t3[r1["C2'"]], x_t3[r1["C1'"]], x_t3[r1["C3'"]], x_t3[r1["O2'"]]
        nq = np.cross(q2 - q1, q3 - q1)
        nq_hat = nq / np.linalg.norm(nq)
        sgn_q = 1.0 if float(np.dot(q4 - q1, nq_hat)) >= 0.0 else -1.0
        x_t3[r1["O2'"]] = q4 - (float(np.dot(q4 - q1, nq_hat)) - sgn_q * 0.01) * nq_hat
        # Near-zero unreliable sign on RNA 2 C2' center (`O2'` placed 1e-6 A off plane)
        r2 = res_maps[(2, 2)]
        w1, w2, w3, w4 = x_t3[r2["C2'"]], x_t3[r2["C1'"]], x_t3[r2["C3'"]], x_t3[r2["O2'"]]
        nw = np.cross(w2 - w1, w3 - w1)
        nw_hat = nw / np.linalg.norm(nw)
        sgn_w = 1.0 if float(np.dot(w4 - w1, nw_hat)) >= 0.0 else -1.0
        x_t3[r2["O2'"]] = w4 - (float(np.dot(w4 - w1, nw_hat)) - sgn_w * 1e-6) * nw_hat

        r_t3 = eval_single_structure_intrinsic_geom_fp64(x_t3, topo, gidx)
        f2_t3 = r_t3["family2_chirality"]
        _require(f2_t3["by_kind"]["prot_ca"]["flip"] == 1 and f2_t3["by_kind"]["rna_sugar"]["flip"] == 1, f"T3 flip count wrong: {f2_t3}")
        _require(f2_t3["by_kind"]["rna_sugar"]["flat_abs_lt_0p10"] == 2 and f2_t3["by_kind"]["rna_sugar"]["flat_rel_lt_0p25"] == 2, f"T3 flat count wrong: {f2_t3}")
        _require(f2_t3["by_kind"]["rna_sugar"]["near_zero_unreliable_sign_lt_1e4"] == 1, f"T3 near_zero wrong: {f2_t3}")
        results["T3_chirality_flip_flat_nearzero"] = {"pass": True, "prot_ca_flip": 1, "rna_sugar_flip": 1, "rna_flat_abs": 2, "rna_near_zero": 1}

        # --- T4: Ring Non-Planarity (+0.40 A on 9-atom purine -> max_oop>0.15 even though rms<=0.134!) & Omega Cis/Twisted ---
        x_t4a = clean_xyz.copy()
        pur_ring = next(r for r in topo["planar_rings"] if r["group_kind"] == "rna_base_core" and r["res_name"] == "A")
        p_pts = x_t4a[pur_ring["atoms"]]
        _, _, vt_p = np.linalg.svd(p_pts - p_pts.mean(axis=0, keepdims=True), full_matrices=False)
        x_t4a[pur_ring["atoms"][0]] += 0.40 * vt_p[-1]
        r_t4a = eval_single_structure_intrinsic_geom_fp64(x_t4a, topo, gidx)
        p_stat = r_t4a["family3_planarity_and_omega"]["ring_planarity_by_group"]["rna_base_core"]
        bad_core_item = r_t4a["outlier_flags"]["ring_core_nonplanar_gt_0p15"]["items"][0]
        _require(p_stat["nonplanar_max_oop_gt_0p15"] == 1 and bad_core_item["max_oop_A"] > 0.15 and bad_core_item["rms_oop_A"] <= 0.134, f"T4a purine planarity check failed: {bad_core_item}")

        # T4b/c/d: Isolated omega rotations around peptide C->N bond axis (rigid suffix!)
        def _rot_peptide_omega(base_x: np.ndarray, aid: int, r_idx: int, deg_rot: float) -> np.ndarray:
            x_out = base_x.copy()
            p_c = x_out[res_maps[(aid, r_idx)]["C"]]
            p_n = x_out[res_maps[(aid, r_idx + 1)]["N"]]
            R_w = _rodrigues_rot(p_n - p_c, math.radians(deg_rot))
            mask_suf = (topo["atom_asym_np"] == aid) & (topo["atom_res_np"] >= r_idx + 1)
            x_out[mask_suf] = (x_out[mask_suf] - p_n) @ R_w.T + p_n
            return x_out

        r_t4b = eval_single_structure_intrinsic_geom_fp64(_rot_peptide_omega(clean_xyz, 0, 3, 180.0), topo, gidx)
        _require(r_t4b["family3_planarity_and_omega"]["omega"]["cis_nonpro"] == 1 and r_t4b["family3_planarity_and_omega"]["omega"]["twisted_all"] == 0, "T4b non-PRO cis failed")
        r_t4c = eval_single_structure_intrinsic_geom_fp64(_rot_peptide_omega(clean_xyz, 0, 11, 180.0), topo, gidx)
        _require(r_t4c["family3_planarity_and_omega"]["omega"]["cis_prepro"] == 1 and r_t4c["family3_planarity_and_omega"]["omega"]["cis_nonpro"] == 0, "T4c pre-PRO cis failed")
        r_t4d = eval_single_structure_intrinsic_geom_fp64(_rot_peptide_omega(clean_xyz, 0, 5, 120.0), topo, gidx)
        _require(
            r_t4d["family3_planarity_and_omega"]["omega"]["cis_nonpro"] == 1
            and r_t4d["family3_planarity_and_omega"]["omega"]["twisted_all"] == 1
            and r_t4d["family3_planarity_and_omega"]["omega"]["twisted_noncis"] == 0,
            "T4d cis+twisted overlap failed",
        )
        results["T4_planarity_and_omega"] = {
            "pass": True,
            "purine_max_oop_A": round(bad_core_item["max_oop_A"], 4),
            "purine_rms_oop_A": round(bad_core_item["rms_oop_A"], 4),
            "cis_nonpro_ok": True, "cis_prepro_ok": True, "cis_twisted_overlap_ok": True,
        }

        # --- T5: Exact Möller-Trumbore Ring Piercings (Isolated Fixtures; Regular-Hexagon Center = EXACT 1!) ---
        phe_ring = next(r for r in topo["piercing_rings"] if r["ring_kind"] == "prot_phe_tyr_6" and r["asym_id"] == 0)

        def _make_regular_hex_phe(base_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            x_h = base_x.copy()
            cen = x_h[phe_ring["polygon_atoms"]].mean(axis=0)
            for k_h, aid_h in enumerate(phe_ring["polygon_atoms"]):
                ang_h = k_h * math.pi / 3.0
                x_h[aid_h] = cen + np.array([1.40 * math.cos(ang_h), 1.40 * math.sin(ang_h), 0.0])
            return x_h, cen

        def _place_residue_leaf_piercer(
            base_x: np.ndarray,
            asym_id: int,
            res_idx: int,
            anchor_atom_name: str,
            leaf_atom_name: str,
            ring_cen: np.ndarray,
            ring_norm: np.ndarray,
            offset_in_plane: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            """Isolated rigid placement of residue `(asym_id, res_idx)` so ONLY the terminal bond
            `(anchor -> leaf)` pierces `ring_cen + offset_in_plane` along `ring_norm` (zero collateral crossings!).
            """
            x_out = base_x.copy()
            am = res_maps[(asym_id, res_idx)]
            ia, il = am[anchor_atom_name], am[leaf_atom_name]
            n_hat = ring_norm / float(np.linalg.norm(ring_norm))
            tgt_pt = ring_cen + (np.zeros(3) if offset_in_plane is None else offset_in_plane)
            # Rigidly rotate & translate entire residue so vector (anchor -> leaf) aligns with +n_hat
            res_ids = sorted(am.values())
            v_cur = x_out[il] - x_out[ia]
            b_len = float(np.linalg.norm(v_cur))
            u_cur = v_cur / b_len
            c_dot = float(np.clip(np.dot(u_cur, n_hat), -1.0, 1.0))
            if abs(c_dot - 1.0) < 1e-9:
                R_al = np.eye(3)
            elif abs(c_dot + 1.0) < 1e-9:
                perp = np.array([1.0, 0.0, 0.0]) if abs(u_cur[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                R_al = _rodrigues_rot(np.cross(u_cur, perp), math.pi)
            else:
                R_al = _rodrigues_rot(np.cross(u_cur, n_hat), math.acos(c_dot))
            pts = (x_out[res_ids] - x_out[ia]) @ R_al.T + (tgt_pt - 0.5 * b_len * n_hat)
            x_out[res_ids] = pts
            return x_out

        # T5a: Regular hexagon exact center diagonal piercing (chain-1 ALA 0 CA-CB -> prot-prot_inter == EXACT 1!)
        x_t5a, phe_cen = _make_regular_hex_phe(clean_xyz)
        x_t5a = _place_residue_leaf_piercer(x_t5a, 1, 0, "CA", "CB", phe_cen, np.array([0.0, 0.0, 1.0]))
        r_t5a = _find_exact_ring_piercings_fp64(x_t5a, topo, gidx)
        _require(r_t5a["primary_total"] == 1 and r_t5a["primary_by_type"]["prot-prot_inter"] == 1, f"T5a regular hexagon center != 1: {r_t5a}")

        # T5b: RNA-RNA intra piercing (RNA r=14 P-OP1 through RNA r=0 ribose 5-ring -> EXACT 1!)
        rib_ring = next(r for r in topo["piercing_rings"] if r["ring_kind"] == "rna_ribose_5" and r["res_idx_0b"] == 0)
        rib_pts = clean_xyz[rib_ring["polygon_atoms"]]
        rib_cen = rib_pts.mean(axis=0)
        _, _, vt_rib = np.linalg.svd(rib_pts - rib_cen, full_matrices=False)
        x_t5b = _place_residue_leaf_piercer(clean_xyz, 2, 14, "P", "OP1", rib_cen, vt_rib[-1])
        r_t5b = _find_exact_ring_piercings_fp64(x_t5b, topo, gidx)
        _require(r_t5b["primary_total"] == 1 and r_t5b["primary_by_type"]["rna-rna_intra"] == 1, f"T5b RNA ribose piercing != 1: {r_t5b}")

        # T5c: Prot-RNA piercing (chain-0 ALA 0 CA-CB through RNA r=4 purine 6-ring -> EXACT 1!)
        pur6_ring = next(r for r in topo["piercing_rings"] if r["ring_kind"] == "rna_pur_6" and r["res_idx_0b"] == 4)
        p6_pts = clean_xyz[pur6_ring["polygon_atoms"]]
        p6_cen = p6_pts.mean(axis=0)
        _, _, vt_p6 = np.linalg.svd(p6_pts - p6_cen, full_matrices=False)
        x_t5c = _place_residue_leaf_piercer(clean_xyz, 0, 0, "CA", "CB", p6_cen, vt_p6[-1])
        r_t5c = _find_exact_ring_piercings_fp64(x_t5c, topo, gidx)
        _require(r_t5c["primary_total"] == 1 and r_t5c["primary_by_type"]["prot-rna"] == 1, f"T5c prot-rna piercing != 1: {r_t5c}")

        # T5d: Adjacent |Δres|==1 zero-shared-atom piercing (chain-0 GLU 3 CD-OE1 through PHE 4 ring -> EXACT 1 aux, 0 primary!)
        x_t5d, phe_cen_d = _make_regular_hex_phe(clean_xyz)
        x_t5d = _place_residue_leaf_piercer(x_t5d, 0, 3, "CD", "OE1", phe_cen_d, np.array([0.0, 0.0, 1.0]), offset_in_plane=np.array([0.25, 0.15, 0.0]))
        r_t5d = _find_exact_ring_piercings_fp64(x_t5d, topo, gidx)
        _require(r_t5d["primary_total"] == 0 and r_t5d["aux_same_chain_adj_zero_shared"] == 1, f"T5d adj piercing != 1: {r_t5d}")

        # T5e: Coplanar segment in ring plane & outside-perimeter near-miss -> EXACT 0 crossings!
        x_t5e, phe_cen_e = _make_regular_hex_phe(clean_xyz)
        # Coplanar: place chain-1 ALA 0 CA-CB strictly inside z = phe_cen_e[2] plane
        x_t5e = _place_residue_leaf_piercer(x_t5e, 1, 0, "CA", "CB", phe_cen_e, np.array([1.0, 0.0, 0.0]))
        # Outside near-miss: place chain-1 ALA 0 shifted 3.0 A outside ring? Use chain-1 TYR 19 CZ-OH 2.5 A outside perimeter
        x_t5e = _place_residue_leaf_piercer(x_t5e, 1, 19, "CZ", "OH", phe_cen_e, np.array([0.0, 0.0, 1.0]), offset_in_plane=np.array([2.5, 0.0, 0.0]))
        r_t5e = _find_exact_ring_piercings_fp64(x_t5e, topo, gidx)
        _require(r_t5e["primary_total"] == 0 and r_t5e["aux_same_chain_adj_zero_shared"] == 0, f"T5e coplanar/outside false hit: {r_t5e}")

        results["T5_exact_moller_trumbore_piercings"] = {
            "pass": True,
            "regular_hexagon_center_exact_1": True,
            "rna_ribose_intra_exact_1": True,
            "prot_rna_exact_1": True,
            "adj_zero_shared_aux_exact_1": True,
            "coplanar_and_outside_exact_0": True,
        }

        # --- T6: 5-Class Steric Spectrum, Full Closed [1.75, 2.25] Disulfide, Adaptive d_min_ex, 1-2/1-3 Exclusion & FP32/FP64 Flip ---
        # T6a: SG-SG at 2.05 A (exempt in disulfide_exempt <2.2) vs non-SG at 2.05 A (NOT exempt)
        x_t6a = clean_xyz.copy()
        sg0, sg1 = res_maps[(0, 1)]["SG"], res_maps[(1, 1)]["SG"]
        x_t6a[sg1] = x_t6a[sg0] + np.array([2.05, 0.0, 0.0])
        cb0, cb1 = res_maps[(0, 0)]["CB"], res_maps[(1, 0)]["CB"]
        x_t6a[cb1] = x_t6a[cb0] + np.array([0.0, 2.05, 0.0])
        sp_t6a = _compute_steric_spectrum_fp64(x_t6a, topo, gidx)
        _require(
            sp_t6a["PP_inter"]["raw"]["lt_2p2"] >= 2
            and sp_t6a["PP_inter"]["n_disulfide_in_closed_1p75_2p25"] == 1
            and sp_t6a["PP_inter"]["n_disulfide_exempted_lt_2p2"] == 1
            and sp_t6a["PP_inter"]["disulfide_exempt"]["lt_2p2"] == sp_t6a["PP_inter"]["raw"]["lt_2p2"] - 1,
            f"T6a SG-SG 2.05 exemption failed: {sp_t6a['PP_inter']}",
        )

        # T6a-2 (§138 regression): Single SG-SG at 2.20, 2.23, 2.25 A BOTH intra-chain nonlocal & inter-chain -> ALL report n_disulfide_in_closed_1p75_2p25 == 1!
        sg0_21 = res_maps[(0, 21)]["SG"]
        for d_test in (2.20, 2.23, 2.25):
            # Inter-chain
            x_di = clean_xyz.copy()
            x_di[sg1] = x_di[sg0] + np.array([d_test, 0.0, 0.0])
            sp_di = _compute_steric_spectrum_fp64(x_di, topo, gidx)
            _require(sp_di["PP_inter"]["n_disulfide_in_closed_1p75_2p25"] == 1, f"T6a-2 inter SG-SG d={d_test} count != 1: {sp_di['PP_inter']}")
            # Intra-chain nonlocal (CYS 1 vs CYS 21 on chain 0)
            x_da = clean_xyz.copy()
            x_da[sg0_21] = x_da[sg0] + np.array([0.0, d_test, 0.0])
            sp_da = _compute_steric_spectrum_fp64(x_da, topo, gidx)
            _require(sp_da["PP_intra_nonlocal"]["n_disulfide_in_closed_1p75_2p25"] == 1, f"T6a-2 intra SG-SG d={d_test} count != 1: {sp_da['PP_intra_nonlocal']}")

        # T6a-3 (§138 regression): 1 SG facing 4 opposite SGs at 1.90, 2.00, 2.10, 2.15 A + 1 CA at 2.30 A -> disulfide_exempt d_min_A == 2.30 (NOT null!)
        x_4sg = clean_xyz.copy()
        # Push rest of chain 0 and chain 1 far away so ONLY sg0 faces the 4 opposite SGs + 1 CA!
        sg0_pos = x_4sg[sg0].copy()
        x_4sg[topo["atom_asym_np"] == 0] += np.array([-200.0, 0.0, 0.0])
        x_4sg[sg0] = sg0_pos
        x_4sg[topo["atom_asym_np"] == 1] += np.array([0.0, 200.0, 0.0])
        for c_res, d_sg, u_dir in (
            (1, 1.90, np.array([1.0, 0.0, 0.0])),
            (21, 2.00, np.array([0.0, 1.0, 0.0])),
            (23, 2.10, np.array([0.0, 0.0, 1.0])),
            (25, 2.15, np.array([-1.0, 0.0, 0.0])),
        ):
            x_4sg[res_maps[(1, c_res)]["SG"]] = x_4sg[sg0] + d_sg * u_dir
        x_4sg[res_maps[(1, 20)]["CA"]] = x_4sg[sg0] + np.array([0.0, -2.30, 0.0])
        sp_4sg = _compute_steric_spectrum_fp64(x_4sg, topo, gidx)
        _require(
            sp_4sg["PP_inter"]["n_disulfide_in_closed_1p75_2p25"] == 4
            and abs(float(sp_4sg["PP_inter"]["raw"]["d_min_A"]) - 1.90) <= 1e-12
            and sp_4sg["PP_inter"]["disulfide_exempt"]["d_min_defined"]
            and abs(float(sp_4sg["PP_inter"]["disulfide_exempt"]["d_min_A"]) - 2.30) <= 1e-12,
            f"T6a-3 4-SG+CA=2.30 adaptive d_min_ex failed: {sp_4sg['PP_inter']}",
        )

        # T6b: SG-SG at 1.40 A (NEVER exempt!) + 1.00 A PR + 1.80 A (<2.0!) + 1.35 A RR/PP_intra/local_adj + 1-2/1-3 exclusion!
        x_t6b = clean_xyz.copy()
        x_t6b[sg1] = x_t6b[sg0] + np.array([1.40, 0.0, 0.0])  # PP_inter SG-SG 1.40 A
        x_t6b[res_maps[(2, 0)]["O2'"]] = x_t6b[res_maps[(0, 0)]["CB"]] + np.array([1.00, 0.0, 0.0])  # PR 1.00 A (<1.2)
        x_t6b[res_maps[(2, 1)]["O2'"]] = x_t6b[res_maps[(0, 2)]["CG"]] + np.array([1.80, 0.0, 0.0])  # PR 1.80 A (<2.0, NOT <1.5!)
        x_t6b[res_maps[(2, 10)]["O2'"]] = x_t6b[res_maps[(2, 2)]["O2'"]] + np.array([1.35, 0.0, 0.0])  # RR_intra 1.35 A
        x_t6b[res_maps[(0, 10)]["CB"]] = x_t6b[res_maps[(0, 2)]["CB"]] + np.array([1.35, 0.0, 0.0])  # PP_intra 1.35 A
        x_t6b[res_maps[(0, 1)]["CB"]] = x_t6b[res_maps[(0, 0)]["O"]] + np.array([0.0, 0.0, 1.35])  # local_adj_non1213 1.35 A
        sp_t6b = _compute_steric_spectrum_fp64(x_t6b, topo, gidx)
        _require(
            sp_t6b["PP_inter"]["raw"]["lt_1p5"] >= 1
            and sp_t6b["PP_inter"]["disulfide_exempt"]["lt_1p5"] == sp_t6b["PP_inter"]["raw"]["lt_1p5"]
            and sp_t6b["PP_inter"]["n_disulfide_in_closed_1p75_2p25"] == 0
            and sp_t6b["PR"]["lt_1p2"] >= 1
            and sp_t6b["PR"]["lt_2p0"] > sp_t6b["PR"]["lt_1p5"]  # 1.80 A hit counted in <2.0 & NOT <1.5!
            and sp_t6b["RR_intra_nonlocal"]["lt_1p5"] >= 1
            and sp_t6b["PP_intra_nonlocal"]["raw"]["lt_1p5"] >= 1
            and sp_t6b["local_adj_non1213"]["lt_1p5"] >= 1,
            f"T6b 5-class steric test failed: {sp_t6b}",
        )
        # Verify exact 1-2 & 1-3 exclusion: compress 1-2 bond ALA 0 CA-CB to 1.00 A & 1-3 N-CB to 1.10 A -> local_adj_non1213 stays 0!
        x_excl = clean_xyz.copy()
        x_excl[res_maps[(0, 0)]["CB"]] = x_excl[res_maps[(0, 0)]["CA"]] + 0.5 * (x_excl[res_maps[(0, 0)]["N"]] - x_excl[res_maps[(0, 0)]["CA"]])
        sp_excl = _compute_steric_spectrum_fp64(x_excl, topo, gidx)
        _require(sp_excl["local_adj_non1213"]["lt_1p2"] == 0, f"T6 1-2/1-3 exclusion leaked into local_adj_non1213: {sp_excl['local_adj_non1213']}")

        # T6c: Codex #1 exact FP32-vs-FP64 boundary vector (1.2000000476837158, 0.8999999165534973, 0.0)
        x_t6c = clean_xyz.astype(np.float32).copy()
        pa_b, ra_b = res_maps[(0, 0)]["CB"], res_maps[(2, 0)]["O2'"]
        x_t6c[pa_b] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        x_t6c[ra_b] = np.array([1.2000000476837158, 0.8999999165534973, 0.0], dtype=np.float32)
        pr_b32 = protein_rna_close_pair_set_typed(x_t6c, topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=1.5)
        pr_b64 = protein_rna_close_pair_set_typed(x_t6c.astype(np.float64), topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=1.5)
        b_pair = (min(pa_b, ra_b), max(pa_b, ra_b))
        _require(b_pair not in pr_b32 and b_pair in pr_b64, f"T6c FP32-vs-FP64 boundary flip failed!")
        results["T6_steric_spectrum_disulfide_and_fp32_fp64_flip"] = {
            "pass": True,
            "sg_sg_2p05_exempted": True,
            "sg_sg_2p20_2p23_2p25_intra_and_inter_all_1": True,
            "sg_4plus_ca2p30_adaptive_dmin_ex_exact_2p30": True,
            "sg_sg_1p40_not_exempted": True,
            "pr_1p80_in_lt2p0_not_lt1p5": True,
            "excl_12_13_verified": True,
            "fp32_vs_fp64_boundary_flip_verified": True,
            "boundary_norm_f32": float(np.linalg.norm(x_t6c[ra_b] - x_t6c[pa_b])),
            "boundary_norm_f64": float(np.linalg.norm(x_t6c[ra_b].astype(np.float64) - x_t6c[pa_b].astype(np.float64))),
        }

        # --- T7: Deterministic Hinge vs Equal-RMSD Jitter + Self/Rigid-Body Nullability ---
        line_ref = np.array([[4.0 * k, 0.0, 0.0] for k in range(15)], dtype=np.float64)
        line_hinge = line_ref.copy()
        pivot = line_ref[7]
        R90 = _rodrigues_rot(np.array([0.0, 0.0, 1.0]), math.radians(90.0))
        line_hinge[8:] = (line_hinge[8:] - pivot) @ R90.T + pivot
        hinge_full = proper_kabsch_rmsd_np(line_hinge, line_ref)
        hinge_l5 = _sliding_window_kabsch_stats(line_hinge, line_ref, 5)
        hinge_ratio = _safe_scale_ratio(hinge_l5, hinge_full)
        _require(hinge_full > 5.0 and abs(hinge_full - 7.966) < 0.01, f"T7 hinge full RMSD unexpected: {hinge_full}")
        _require(hinge_l5["median_A"] < 1e-12 and hinge_ratio["defined"] and hinge_ratio["value"] < 0.05, f"T7 hinge L5 failed: {hinge_l5}")

        # Rescale fixed-seed isotropic Gaussian jitter to match `hinge_full` within <= 1e-6 A
        rng_j = np.random.default_rng(20261229)
        raw_noise = rng_j.normal(0.0, 1.0, size=line_ref.shape)
        lo_s, hi_s = 0.0, 50.0
        for _ in range(80):
            mid_s = 0.5 * (lo_s + hi_s)
            if proper_kabsch_rmsd_np(line_ref + mid_s * raw_noise, line_ref) < hinge_full:
                lo_s = mid_s
            else:
                hi_s = mid_s
        line_jit = line_ref + 0.5 * (lo_s + hi_s) * raw_noise
        jit_full = proper_kabsch_rmsd_np(line_jit, line_ref)
        jit_l5 = _sliding_window_kabsch_stats(line_jit, line_ref, 5)
        jit_ratio = _safe_scale_ratio(jit_l5, jit_full)
        _require(abs(jit_full - hinge_full) <= 1e-6, f"T7 jitter full RMSD mismatch: {jit_full} vs {hinge_full}")
        _require(jit_ratio["defined"] and jit_ratio["value"] > 0.40, f"T7 jitter ratio too low: {jit_ratio}")

        # Self-comparison (U/U) & exact global rigid-body transform -> null + defined=False + full_chain_rmsd_le_1e-6!
        R_rig = _rodrigues_rot(np.array([1.0, 2.0, 3.0]), math.radians(47.0))
        x_rigid = clean_xyz @ R_rig.T + np.array([12.3, -4.5, 8.9])
        ms_self = eval_structure_vs_ref_multiscale_fp64(clean_xyz, clean_xyz, topo)
        ms_rig = eval_structure_vs_ref_multiscale_fp64(x_rigid, clean_xyz, topo)
        _require(ms_self["rna_chain_2"]["full_chain_rmsd_A"] <= 1e-12 and not ms_self["rna_chain_2"]["scale_ratios"]["R_rna_5_vs_full"]["defined"], "T7 self nullability failed")
        _require(ms_rig["rna_chain_2"]["full_chain_rmsd_A"] <= 1e-12 and ms_rig["rna_chain_2"]["scale_ratios"]["R_rna_5_vs_full"]["reason"] == "full_chain_rmsd_le_1e-6", "T7 rigid-body nullability failed")
        _require(not ms_rig["rna_chain_2"]["sliding_windows"]["L25"]["defined"] and ms_rig["rna_chain_2"]["sliding_windows"]["L25"]["reason"] == "window_exceeds_chain_len", "T7 short-chain L25 nullability failed")
        results["T7_multiscale_hinge_vs_jitter_and_nullability"] = {
            "pass": True,
            "hinge_full_rmsd_A": round(hinge_full, 4),
            "hinge_R_5_vs_15": round(float(hinge_ratio["value"]), 6),
            "jitter_full_rmsd_A": round(jit_full, 4),
            "jitter_R_5_vs_15": round(float(jit_ratio["value"]), 4),
            "self_and_rigid_null_ok": True,
        }

        # --- T8: Decoupled Synthetic 18+1 Stage-1 Bundle (Exact Prod Format) + PR ±2 (9,1) / A-B Copy / Degeneracy ---
        syn_pids = ("pkt_01", "pkt_03", "pkt_04", "pkt_06")
        def _mk_pkt(pairs_1b: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
            return {"denom_k": 5.0, "restraints": [{"entity_a": 0, "res_a": pa, "atom_a": "CA", "entity_b": 1, "res_b": rb, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0} for pa, rb in pairs_1b]}
        syn_packets = {
            "pkt_01": _mk_pkt([(1, 1), (3, 3), (5, 5), (7, 7), (9, 9)]),
            "pkt_03": _mk_pkt([(2, 2), (4, 4), (6, 6), (8, 8), (10, 10)]),
            "pkt_04": _mk_pkt([(11, 2), (12, 4), (13, 6), (14, 8), (15, 10)]),
            "pkt_06": _mk_pkt([(1, 3), (3, 5), (5, 7), (7, 9), (9, 1)]),
        }
        syn_w = {
            "pkt_01": _mk_pkt([(1, 3), (3, 5), (5, 7), (7, 9), (9, 1)])["restraints"],
            "pkt_03": _mk_pkt([(2, 4), (4, 6), (6, 8), (8, 10), (10, 2)])["restraints"],
            "pkt_04": _mk_pkt([(11, 4), (12, 6), (13, 8), (14, 10), (15, 2)])["restraints"],
            "pkt_06": syn_packets["pkt_01"]["restraints"],
        }
        # Test exact PR ±2 localization (§138): plant 1-based (prot 9 -> 0-based 8, rna 1 -> 0-based 0) pair on copy 0 vs copy 1!
        p9_copy0_atom = res_maps[(0, 8)]["CA"]
        p9_copy1_atom = res_maps[(1, 8)]["CA"]
        r1_atom = res_maps[(2, 0)]["C1'"]
        loc_01_c = eval_pr_pm2_localization([(p9_copy0_atom, r1_atom)], syn_packets["pkt_01"]["restraints"], topo, assigned_copy=0)
        loc_06_w_on_c = eval_pr_pm2_localization([(p9_copy0_atom, r1_atom)], syn_packets["pkt_06"]["restraints"], topo, assigned_copy=0)
        loc_06_w_on_w = eval_pr_pm2_localization([(p9_copy0_atom, r1_atom)], syn_w["pkt_06"], topo, assigned_copy=0)
        loc_06_wB_on_c_copy0 = eval_pr_pm2_localization([(p9_copy0_atom, r1_atom)], syn_packets["pkt_06"]["restraints"], topo, assigned_copy=1)
        loc_06_wB_on_c_copy1 = eval_pr_pm2_localization([(p9_copy1_atom, r1_atom)], syn_packets["pkt_06"]["restraints"], topo, assigned_copy=1)
        loc_zero_pr = eval_pr_pm2_localization([], syn_packets["pkt_06"]["restraints"], topo, assigned_copy=0)
        _require(
            loc_01_c["both_ends_same_restraint_pm2_any_copy"] == 0
            and loc_06_w_on_c["both_ends_same_restraint_pm2_any_copy"] == 1
            and loc_06_w_on_c["both_ends_same_restraint_pm2_assigned_copy"] == 1
            and loc_06_w_on_w["both_ends_same_restraint_pm2_any_copy"] == 0
            and loc_06_wB_on_c_copy0["both_ends_same_restraint_pm2_assigned_copy"] == 0
            and loc_06_wB_on_c_copy1["both_ends_same_restraint_pm2_assigned_copy"] == 1
            and not loc_zero_pr["both_ends_same_restraint_pm2_any_copy_frac"]["defined"]
            and loc_zero_pr["both_ends_same_restraint_pm2_any_copy_frac"]["reason"] == "zero_pr_lt15",
            "T8 PR ±2 (9,1) / assigned-copy / zero-denom regression failed!",
        )

        syn_s1_dir = td / "syn_stage1_bundle"
        syn_s1_shas = _build_synthetic_stage1_bundle(
            syn_s1_dir, base_pkg=base_pkg, base_xyz=clean_xyz, packets_by_id=syn_packets, w_restraints_by_id=syn_w, pids=syn_pids, S=5
        )
        syn_out_dir = td / "syn_stage1b_out"
        syn_run = execute_stage1b_audit_core(
            stage1_bundle_dir=syn_s1_dir,
            expected_stage1_file_shas=syn_s1_shas,
            base_topo_pkg=base_pkg,
            packets_by_id=syn_packets,
            provenance={"mode": "synthetic_t8", "uid": os.getuid()},
            out_dir=syn_out_dir,
            run_mode="SYNTHETIC_T8",
            expected_pids=syn_pids,
            expected_S=5,
            expected_a_pad=int(topo["a_pad"]),
            expected_n_unique_groups=16,
            expected_duplicate_pairs=EXPECTED_DUPLICATE_ARM_PAIRS,
        )
        rt_ok = verify_published_stage1b_bundle_roundtrip(
            syn_out_dir,
            expected_stage1_lock_shas=sidecar["stage1_binding_shas"],
            expected_pids=syn_pids,
            expected_n_arms=18,
            expected_n_samples=5,
            expected_n_unique_groups=16,
        )
        _require(rt_ok["roundtrip_ok"] and rt_ok["n_unique_groups"] == 16 and rt_ok["pr_pm2_reverified"] and rt_ok["outliers_reverified"], f"T8 roundtrip failed: {rt_ok}")
        # Verify independent vs_B multiscale summary keys present
        f90_abs = syn_run["audit_obj"]["part_b_summaries_three_denominators"]["formal_90_slots"]["pooled_absolute"]
        _require("rna_full_rmsd_vs_B_A" in f90_abs and "homodimer_0_1_ca_rmsd_vs_B_A" in f90_abs, "Missing vs_B multiscale summary keys!")
        results["T8_synthetic_18plus1_and_pr_pm2_exact"] = {
            "pass": True,
            "n_l3_slots_verified": syn_run["audit_obj"]["part_a_legacy_fp32_reverification"]["n_l3_slots_verified"],
            "n_w_self_slots_verified": syn_run["audit_obj"]["part_a_legacy_fp32_reverification"]["n_w_self_slots_verified"],
            "n_unique_groups": rt_ok["n_unique_groups"],
            "pr_pm2_9_1_both_any_0_1_0_ok": True,
            "pr_pm2_assigned_copy_and_zero_denom_ok": True,
            "vs_B_multiscale_summaries_present": True,
            "roundtrip_ok": True,
        }

        # --- Coordinate-Degeneracy Non-Crashing Audit Test (Collapsed Ring Rank + Collinear Nonzero Bond Angle!) ---
        x_deg = clean_xyz.copy()
        # 1. Collapse PHE 4 6-ring atoms to one point -> 4 degenerate ring triangles + 1 degenerate planar ring (NOT counted as normal planar ring!)
        for aid_h in phe_ring["polygon_atoms"]:
            x_deg[aid_h] = phe_cen
        # 2. Make ALA 0 N - CA - CB exact nonzero collinear (180 deg, sin=0, lengths nonzero!)
        ia_ca_d, ia_n_d, ia_cb_d = res_maps[(0, 0)]["CA"], res_maps[(0, 0)]["N"], res_maps[(0, 0)]["CB"]
        u_nc = x_deg[ia_ca_d] - x_deg[ia_n_d]
        u_nc = u_nc / np.linalg.norm(u_nc)
        x_deg[ia_cb_d] = x_deg[ia_ca_d] + 1.53 * u_nc
        r_deg = eval_single_structure_intrinsic_geom_fp64(x_deg, topo, gidx)
        und_d = r_deg["undeterminables"]
        _require(und_d["coordinate_degeneracy_undeterminables"]["degenerate_ring_triangle"] == 4, f"Degenerate tri != 4: {und_d}")
        _require(und_d["coordinate_degeneracy_undeterminables"]["degenerate_planar_ring"] == 1, f"Degenerate planar ring != 1: {und_d}")
        _require(r_deg["family3_planarity_and_omega"]["ring_planarity_by_group"]["prot_arom_core"]["n_degenerate"] == 1, "Planar ring n_degenerate != 1")
        _require(und_d["coordinate_degeneracy_undeterminables"]["collinear_bond_angle"] >= 1, f"Collinear nonzero bond angle missed: {und_d}")
        _require(len(und_d["coordinate_degeneracy_items"]) == und_d["coordinate_degeneracy_total"], "Degeneracy item list length != total")
        results["T8b_coord_degeneracy_rank_and_collinear"] = {
            "pass": True,
            "degenerate_ring_triangle": 4,
            "degenerate_planar_ring": 1,
            "collinear_bond_angle": und_d["coordinate_degeneracy_undeterminables"]["collinear_bond_angle"],
            "n_degeneracy_items_with_locations": len(und_d["coordinate_degeneracy_items"]),
        }

        # --- T9: True Two-Process Cross-Stage Integration Test (Frozen Stage-1 v2 `2bc4a130` -> Stage-1B v2!) ---
        s1_runner_path = C3D / "run_phase5_card3_stage1_boltz2_contact_cond_v2.py"
        _require(s1_runner_path.exists() and sha256_file(s1_runner_path) == EXPECTED_STAGE1_RUNNER_V2_SHA256, "Frozen Stage-1 v2 runner SHA mismatch!")
        cs_dir = td / "t9_cross_stage"
        cs_dir.mkdir()
        cs_a3m = cs_dir / "cs_prot.a3m"
        cs_prot_seq = "ACDEFGHIKLMNPQRWSTVY"  # 20aa x 2 + 15nt matches Codex #1 §138 cross-stage spec
        cs_rna_seq = "ACGUACGUACGUACG"
        cs_a3m.write_text(f">q\n{cs_prot_seq}\n>h1\n{cs_prot_seq}\n", encoding="utf-8")
        cs_s1_out = cs_dir / "stage1_v2_prod_bundle"
        cs_pkts_path = cs_dir / "cs_packets.json"
        # Packets with W(pkt_06) == C(pkt_01) under s=1 cyclic shift!
        cs_packets = {
            "pkt_01": _mk_pkt([(1, 1), (3, 3), (5, 5), (7, 7), (9, 9)]),
            "pkt_03": _mk_pkt([(2, 2), (4, 4), (6, 6), (8, 8), (10, 10)]),
            "pkt_04": _mk_pkt([(11, 2), (12, 4), (13, 6), (14, 8), (15, 10)]),
            "pkt_06": _mk_pkt([(1, 9), (3, 1), (5, 3), (7, 5), (9, 7)]),  # s=1 cyclic shift on (1,9),(3,1),(5,3),(7,5),(9,7) -> (1,1),(3,3),(5,5),(7,7),(9,9) == C(pkt_01)!
        }
        cs_pkts_path.write_text(strict_json_dumps(cs_packets), encoding="utf-8")

        producer_code = f"""
import json, sys, torch
from pathlib import Path
torch.set_num_threads(4)
sys.path.insert(0, {str(C3D)!r})
import run_phase5_card3_stage1_boltz2_contact_cond_v2 as s1
s1.lock_fp32_deterministic()
s1.seed_all_rngs(s1.FEAT_NP_SEED)
base = s1.build_boltz2_offline_base_features(
    name="cs_20aa_15nt",
    prot_seq={cs_prot_seq!r},
    rna_seq={cs_rna_seq!r},
    prot_a3m_path=Path({str(cs_a3m)!r}),
    mol_dir=s1.BOLTZ_MOLS_DIR,
    feat_np_seed=s1.FEAT_NP_SEED,
    feat_torch_seed=s1.FEAT_TORCH_SEED,
    a3m_parse_max_seqs=64,
    featurizer_max_seqs=64,
    compute_frames=True,
)
syn_model = s1._SyntheticBoltz2Host(token_s=16, token_z=16, atom_s=16, atom_z=8).float().eval().requires_grad_(False)
pkts = json.loads(Path({str(cs_pkts_path)!r}).read_text(encoding="utf-8"))
steering_off = {{"fk_steering": False, "num_particles": 1, "fk_lambda": 4.0, "fk_resampling_interval": 3, "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 0}}
with s1.ExclusiveRunPublisher(Path({str(cs_s1_out)!r})) as pub:
    res = s1.execute_stage1_pipeline_core(
        publisher=pub, model=syn_model, base_pkg=base, packet_ids=s1.SELECTED_9N9C_OIDS,
        packets_by_id=pkts, entity_lengths={{0: {len(cs_prot_seq)}, 1: {len(cs_rna_seq)}}},
        steering_args=steering_off, recycling_steps=1, num_sampling_steps=4, multiplicity=5,
        max_parallel_samples=5, tape_base_seed=s1.TAPE_BASE_SEED, device=torch.device("cpu"),
        run_mode="synthetic_cpu_smoke", provenance_meta={{"cross_stage_producer": "2bc4a130"}},
        expected_ckpt_audit={{"strict_ckpt_load": True, "n_nonfinite_params": 0}},
    )
assert res["technical_gates_pass"], res
"""
        child_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NUMBA_CACHE_DIR=str(_ISOLATED_NUMBA_DIR), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        proc_cs = subprocess.run(
            [sys.executable, "-c", producer_code],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        _require(proc_cs.returncode == 0, f"T9 frozen Stage-1 v2 child producer failed (rc={proc_cs.returncode}):\n{proc_cs.stderr[-800:]}")

        # Now Stage-1B v2 builds topology independently from scratch and consumes UNMODIFIED Stage-1 v2 4-file bundle!
        cs_s1_shas = {
            fn: sha256_file(cs_s1_out / fn)
            for fn in ("PUBLISH_MANIFEST.json", "stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt")
        }
        cs_topo_pkg = build_boltz2_offline_ref_free_topology(
            name="cs_20aa_15nt",
            prot_seq=cs_prot_seq,
            rna_seq=cs_rna_seq,
            prot_a3m_path=cs_a3m,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            a3m_parse_max_seqs=64,
            featurizer_max_seqs=64,
        )
        cs_s1b_out = cs_dir / "stage1b_v2_consumed_bundle"
        cs_run = execute_stage1b_audit_core(
            stage1_bundle_dir=cs_s1_out,
            expected_stage1_file_shas=cs_s1_shas,
            base_topo_pkg=cs_topo_pkg,
            packets_by_id=cs_packets,
            provenance={"mode": "cross_stage_2bc4a130_to_stage1b_v2", "producer_sha256": EXPECTED_STAGE1_RUNNER_V2_SHA256},
            out_dir=cs_s1b_out,
            run_mode="SYNTHETIC_CROSS_STAGE_T9",
            expected_pids=syn_pids,
            expected_S=5,
            expected_a_pad=int(cs_topo_pkg["runtime_topo"]["a_pad"]),
            expected_n_unique_groups=16,
            expected_duplicate_pairs=EXPECTED_DUPLICATE_ARM_PAIRS,
        )
        cs_rt = verify_published_stage1b_bundle_roundtrip(
            cs_s1b_out,
            expected_stage1_lock_shas=cs_topo_pkg["sidecar"]["stage1_binding_shas"],
            expected_pids=syn_pids,
            expected_n_arms=18,
            expected_n_samples=5,
            expected_n_unique_groups=16,
        )
        cs_pa = cs_run["audit_obj"]["part_a_legacy_fp32_reverification"]
        _require(cs_rt["roundtrip_ok"] and cs_pa["n_unique_arm_coord_tensors"] == 16 and cs_pa["n_l3_slots_verified"] == 120 and cs_pa["n_w_self_slots_verified"] == 40, f"T9 cross-stage verification failed: {cs_pa}")
        results["T9_cross_stage_frozen_2bc4a130_two_process"] = {
            "pass": True,
            "producer_sha256": EXPECTED_STAGE1_RUNNER_V2_SHA256,
            "n_unique_groups": cs_pa["n_unique_arm_coord_tensors"],
            "n_l3_slots_verified": cs_pa["n_l3_slots_verified"],
            "n_w_self_slots_verified": cs_pa["n_w_self_slots_verified"],
            "n_geom_arm_slots_verified": cs_pa["n_geom_arm_slots_verified"],
            "max_huber_abs_diff_A2": round(float(cs_pa["max_huber_abs_diff_A2"]), 9),
            "max_fp32_vs_fp64_huber_diff_A2": round(float(cs_pa["max_fp32_vs_fp64_huber_diff_A2"]), 6),
            "roundtrip_ok": True,
        }

        # --- Full Negative, Semantic Tamper & Rollback Suite (asserting exact target gate + RUN_FAILED.json!) ---
        def _assert_only_run_failed_0444(d: Path, tag: str) -> None:
            fs = sorted(p.name for p in d.iterdir())
            _require(fs == ["RUN_FAILED.json"], f"{tag}: expected only RUN_FAILED.json, got {fs}")
            _require(stat.S_IMODE((d / "RUN_FAILED.json").stat().st_mode) == 0o444, f"{tag}: RUN_FAILED not 0444")

        def _rehash_stage1b_pub_audit(pub_d: Path, mutate_audit_fn: Callable[[Dict[str, Any]], None]) -> None:
            au_p = pub_d / "stage1b_9N9C_u_intrinsic_geom_audit.json"
            mn_p = pub_d / "PUBLISH_MANIFEST.json"
            os.chmod(str(au_p), 0o644)
            os.chmod(str(mn_p), 0o644)
            au_d = json.loads(au_p.read_text(encoding="utf-8"))
            mutate_audit_fn(au_d)
            au_b = strict_json_dumps(au_d).encode("utf-8")
            au_p.write_bytes(au_b)
            mn_d = json.loads(mn_p.read_text(encoding="utf-8"))
            mn_d["files"]["stage1b_9N9C_u_intrinsic_geom_audit.json"] = {"mode": "0444", "size_bytes": len(au_b), "sha256": sha256_bytes(au_b)}
            mn_p.write_text(strict_json_dumps(mn_d), encoding="utf-8")
            os.chmod(str(au_p), 0o444)
            os.chmod(str(mn_p), 0o444)

        # N1: Wrong atom_names_sha256 (manifest re-hashed -> provably hits G_TOPO!)
        b_n1 = td / "neg_n1_atom_sha"
        s_n1 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n1, mutate_lock_fn=lambda lk: lk["topology"].__setitem__("atom_names_sha256", "0" * 64), rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n1, expected_stage1_file_shas=s_n1, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n1", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N1_wrong_atom_names_sha", expect_substr="G_TOPO: atom_names_sha256", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n1", "N1")

        # N2: Wrong shared_feats_base_shas entry (manifest re-hashed -> hits G_TOPO!)
        b_n2 = td / "neg_n2_shared_sha"
        s_n2 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n2, mutate_lock_fn=lambda lk: lk["shared_feats_base_shas"].__setitem__("atom_pad_mask", "f" * 64), rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n2, expected_stage1_file_shas=s_n2, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n2", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N2_wrong_shared_feats_sha", expect_substr="G_TOPO: shared_feats_base_shas", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n2", "N2")

        # N3: Tampered Stage-1 .pt file SHA vs expected_stage1_file_shas
        b_n3 = td / "neg_n3_pt_sha"
        _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n3, mutate_raw_coords_fn=lambda rc: rc["U"].add_(1e-2), rehash_manifest=False)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n3, expected_stage1_file_shas=syn_s1_shas, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n3", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N3_tampered_pt_sha", expect_substr="Stage-1 file stage1_9N9C_u_boltz2_raw_coords.pt SHA mismatch", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n3", "N3")

        # N4: Semantic tamper loss_ca_c1_C +1e-3 (outer manifest re-hashed -> hits G_REVERIFY_S1!)
        b_n4 = td / "neg_n4_loss_tamper"
        def _tamper_loss(lk):
            lk["l3_slots_raw"]["C_A"]["pkt_01"][0]["loss_ca_c1_C"] += 1e-3
        s_n4 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n4, mutate_lock_fn=_tamper_loss, rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n4, expected_stage1_file_shas=s_n4, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n4", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N4_semantic_tamper_loss_ca_c1_C", expect_substr="G_REVERIFY_S1 Huber mismatch", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n4", "N4")

        # N5: Semantic tamper pr_lt15_total +1 (outer manifest re-hashed -> hits G_REVERIFY_S1!)
        b_n5 = td / "neg_n5_pr_tamper"
        def _tamper_pr(lk):
            lk["l3_slots_raw"]["C_A"]["pkt_01"][0]["geom"]["pr_lt15_total"] += 1
        s_n5 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n5, mutate_lock_fn=_tamper_pr, rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n5, expected_stage1_file_shas=s_n5, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n5", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N5_semantic_tamper_pr_lt15_total", expect_substr="G_REVERIFY_S1 pr_lt15_total mismatch", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n5", "N5")

        # N6: Semantic tamper loss_ca_c1_W_self +1e-3 (outer manifest re-hashed -> hits G_REVERIFY_S1!)
        b_n6 = td / "neg_n6_wself_tamper"
        def _tamper_wself(lk):
            lk["l3_slots_raw"]["W_B"]["pkt_04"][2]["loss_ca_c1_W_self"] += 1e-3
        s_n6 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n6, mutate_lock_fn=_tamper_wself, rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n6, expected_stage1_file_shas=s_n6, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n6", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N6_semantic_tamper_W_self", expect_substr="G_REVERIFY_S1 W_self loss mismatch", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n6", "N6")

        # N7: Non-finite NaN coordinate (formal_coord_shas + manifest updated -> provably hits finiteness check!)
        b_n7 = td / "neg_n7_nan_coord"
        nan_sha_holder: Dict[str, str] = {}
        def _tamper_nan(rc):
            rc["B"][0, 0, 0] = float("nan")
            nan_sha_holder["B"] = sha256_tensor(rc["B"])
        s_n7 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n7, mutate_raw_coords_fn=_tamper_nan, mutate_lock_fn=lambda lk: lk["coord_bundle_audit"]["formal_coord_shas"].__setitem__("B", nan_sha_holder["B"]), rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n7, expected_stage1_file_shas=s_n7, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n7", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N7_nan_coord_rejected", expect_substr="Non-finite coordinates in B", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n7", "N7")

        # N8: Semantic tampered sidecar atom name (outer manifest & audit sidecar_sha updated -> hits standalone sidecar rebuild!)
        pub_n8 = td / "neg_n8_sidecar_tamper"
        shutil.copytree(str(syn_out_dir), str(pub_n8))
        sc_p8 = pub_n8 / "boltz2_9n9c_8013_ref_free_topology.json"
        au_p8 = pub_n8 / "stage1b_9N9C_u_intrinsic_geom_audit.json"
        mn_p8 = pub_n8 / "PUBLISH_MANIFEST.json"
        for fp in (sc_p8, au_p8, mn_p8):
            os.chmod(str(fp), 0o644)
        sc_d8 = json.loads(sc_p8.read_text(encoding="utf-8"))
        sc_d8["atoms"][0]["name"] = "XX"
        sc_b8 = strict_json_dumps(sc_d8).encode("utf-8")
        sc_p8.write_bytes(sc_b8)
        au_d8 = json.loads(au_p8.read_text(encoding="utf-8"))
        au_d8["sidecar_binding"]["sidecar_sha256"] = sha256_bytes(sc_b8)
        au_d8["sidecar_binding"]["sidecar_bytes"] = len(sc_b8)
        au_b8 = strict_json_dumps(au_d8).encode("utf-8")
        au_p8.write_bytes(au_b8)
        mn_d8 = json.loads(mn_p8.read_text(encoding="utf-8"))
        mn_d8["files"]["boltz2_9n9c_8013_ref_free_topology.json"] = {"mode": "0444", "size_bytes": len(sc_b8), "sha256": sha256_bytes(sc_b8)}
        mn_d8["files"]["stage1b_9N9C_u_intrinsic_geom_audit.json"] = {"mode": "0444", "size_bytes": len(au_b8), "sha256": sha256_bytes(au_b8)}
        mn_p8.write_text(strict_json_dumps(mn_d8), encoding="utf-8")
        for fp in (sc_p8, au_p8, mn_p8):
            os.chmod(str(fp), 0o444)
        neg_tests.append(_expect_raises(lambda: verify_published_stage1b_bundle_roundtrip(pub_n8, expected_stage1_lock_shas=sidecar["stage1_binding_shas"]), "N8_semantic_disk_sidecar_tamper_rejected", expect_substr="Standalone sidecar rebuild SHA mismatch", redact_path=td))

        # N8b: Raw disk sidecar corruption without updating manifest -> caught by manifest byte/SHA check!
        pub_n8b = td / "neg_n8b_raw_disk_corrupt"
        shutil.copytree(str(syn_out_dir), str(pub_n8b))
        sc_p8b = pub_n8b / "boltz2_9n9c_8013_ref_free_topology.json"
        os.chmod(str(sc_p8b), 0o644)
        sc_p8b.write_bytes(sc_p8b.read_bytes() + b" ")
        os.chmod(str(sc_p8b), 0o444)
        neg_tests.append(_expect_raises(lambda: verify_published_stage1b_bundle_roundtrip(pub_n8b, expected_stage1_lock_shas=sidecar["stage1_binding_shas"]), "N8b_raw_disk_manifest_mismatch_rejected", expect_substr="Byte len mismatch", redact_path=td))

        # N9: Tampered summary scalar (with manifest SHA updated -> caught by re-aggregation!)
        pub_n9 = td / "neg_n9_summary_tamper"
        shutil.copytree(str(syn_out_dir), str(pub_n9))
        _rehash_stage1b_pub_audit(pub_n9, lambda d: d["part_b_summaries_three_denominators"]["formal_90_slots"]["pooled_absolute"]["chain_breaks_total"].__setitem__("mean", 99.0))
        neg_tests.append(_expect_raises(lambda: verify_published_stage1b_bundle_roundtrip(pub_n9, expected_stage1_lock_shas=sidecar["stage1_binding_shas"]), "N9_disk_summary_tamper_reagg_rejected", expect_substr="Round-trip summary re-aggregation mismatch", redact_path=td))

        # N9b (§138 regression): Tampered PR ±2 localization table (with manifest SHA refreshed -> caught by round-trip rebuild!)
        pub_n9b = td / "neg_n9b_pr_loc_tamper"
        shutil.copytree(str(syn_out_dir), str(pub_n9b))
        _rehash_stage1b_pub_audit(pub_n9b, lambda d: d["part_b_pr_pm2_localization"]["pkt_01"]["C_A"]["against_original_C_fp64_mean"]["pr_lt15_total"].__setitem__("mean", 77.0))
        neg_tests.append(_expect_raises(lambda: verify_published_stage1b_bundle_roundtrip(pub_n9b, expected_stage1_lock_shas=sidecar["stage1_binding_shas"]), "N9b_disk_pr_loc_tamper_reagg_rejected", expect_substr="Round-trip PR ±2 localization mismatch", redact_path=td))

        # N9c (§138 regression): Deleted/mutated outliers_by_slot (with manifest SHA refreshed -> caught by round-trip rebuild!)
        pub_n9c = td / "neg_n9c_outliers_tamper"
        shutil.copytree(str(syn_out_dir), str(pub_n9c))
        _rehash_stage1b_pub_audit(pub_n9c, lambda d: d.__setitem__("outliers_by_slot", [{"arm_key": "FAKE", "sample_idx": 0}]))
        neg_tests.append(_expect_raises(lambda: verify_published_stage1b_bundle_roundtrip(pub_n9c, expected_stage1_lock_shas=sidecar["stage1_binding_shas"]), "N9c_disk_outliers_tamper_reagg_rejected", expect_substr="Round-trip outliers_by_slot mismatch", redact_path=td))

        # N10: Post-write round-trip failure inside ExclusiveRunPublisher.commit_0444 rolls back to SOLELY 0444 RUN_FAILED.json!
        rb_dir = td / "neg_n10_rollback"
        def _run_failing_publish():
            with ExclusiveRunPublisher(rb_dir) as pub:
                pub.commit_0444(
                    {"a.json": b"{}\n", "b.json": b"{}\n"},
                    verifier_fn=lambda d: (_ for _ in ()).throw(RuntimeError("simulated_roundtrip_failure")),
                )
        neg_tests.append(_expect_raises(_run_failing_publish, "N10_post_write_verifier_failure_rollback", expect_substr="simulated_roundtrip_failure", redact_path=td))
        _assert_only_run_failed_0444(rb_dir, "N10")

        # N10b (§138 regression): ONLY final read-only integrity check fails inside `_post_write_verifier` -> rolls back cleanly to SOLELY 0444 RUN_FAILED.json!
        b_n10b = td / "neg_n10b_src_bundle"
        s_n10b = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n10b, rehash_manifest=False)
        out_n10b = td / "out_n10b_final_ro_fail"
        def _mutate_src_right_before_final_ro():
            fp_m = b_n10b / "PUBLISH_MANIFEST.json"
            os.chmod(str(fp_m), 0o644)
            fp_m.write_bytes(fp_m.read_bytes() + b" ")
            os.chmod(str(fp_m), 0o444)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n10b, expected_stage1_file_shas=s_n10b, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=out_n10b, run_mode="NEG", expected_a_pad=int(topo["a_pad"]), _post_write_before_final_readonly_hook=_mutate_src_right_before_final_ro), "N10b_only_final_readonly_check_fail_rollback", expect_substr="Stage-1 file PUBLISH_MANIFEST.json SHA mismatch", redact_path=td))
        _assert_only_run_failed_0444(out_n10b, "N10b")

        # N11: Existing directory pre-claim overwrite rejection (ZERO writes, sentinel untouched!)
        ex_dir = td / "neg_n11_existing_dir"
        ex_dir.mkdir()
        sentinel = ex_dir / "SENTINEL.txt"
        sentinel.write_text("UNTOUCHED_SENTINEL", encoding="utf-8")
        def _try_overwrite():
            with ExclusiveRunPublisher(ex_dir):
                pass
        neg_tests.append(_expect_raises(_try_overwrite, "N11_existing_dir_overwrite_rejected_untouched", expect_substr="FileExistsError", redact_path=td))
        _require(sorted(p.name for p in ex_dir.iterdir()) == ["SENTINEL.txt"] and sentinel.read_text() == "UNTOUCHED_SENTINEL", "N11 modified existing dir!")

        # N12: Standalone sidecar rebuild rejects tampered sidecar frames_idx
        sc_bad = json.loads(strict_json_dumps(sidecar))
        sc_bad["tokens"][0]["frames_idx_triple"][0] = int(sc_bad["tokens"][0]["frames_idx_triple"][0]) + 1
        neg_tests.append(_expect_raises(lambda: verify_sidecar_standalone_rebuild(sc_bad, expected_shas=sidecar["stage1_binding_shas"]), "N12_sidecar_standalone_rebuild_tamper_rejected", expect_substr="Standalone sidecar rebuild SHA mismatch", redact_path=td))

        # N13: Unexpected topology undeterminable fails audit completeness & rolls back to RUN_FAILED.json!
        bad_topo_pkg = {
            **base_pkg,
            "runtime_topo": {**topo, "unexpected_topo_undeterminables": ["planted_missing_atom"]},
        }
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=syn_s1_dir, expected_stage1_file_shas=syn_s1_shas, base_topo_pkg=bad_topo_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n13", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N13_unexpected_undeterminable_rejected", expect_substr="G_AUDIT_COMPLETENESS", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n13", "N13")

        # N14 (§138 regression): Wrong t_pad in Stage-1 lock (manifest re-hashed -> hits G_TOPO: t_pad mismatch!)
        b_n14 = td / "neg_n14_tpad"
        s_n14 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n14, mutate_lock_fn=lambda lk: lk["topology"].__setitem__("t_pad", int(topo["t_pad"]) + 1), rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n14, expected_stage1_file_shas=s_n14, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n14", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N14_wrong_t_pad_rejected", expect_substr="G_TOPO: t_pad mismatch", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n14", "N14")

        # N15 (§138 regression): Bare tensor in r2_repeat_excluded_coords.pt (instead of 1-key dict) rejected!
        b_n15 = td / "neg_n15_r2_bare_tensor"
        s_n15 = _clone_and_tamper_synthetic_bundle(syn_s1_dir, b_n15, replace_r2_obj_fn=lambda d: d[R2_REPEAT_DICT_KEY], rehash_manifest=True)
        neg_tests.append(_expect_raises(lambda: execute_stage1b_audit_core(stage1_bundle_dir=b_n15, expected_stage1_file_shas=s_n15, base_topo_pkg=base_pkg, packets_by_id=syn_packets, provenance={}, out_dir=td / "out_n15", run_mode="NEG", expected_a_pad=int(topo["a_pad"])), "N15_r2_bare_tensor_rejected", expect_substr="r2_repeat_excluded_coords.pt must be dict", redact_path=td))
        _assert_only_run_failed_0444(td / "out_n15", "N15")

    report = {
        "schema": "phase5_card3_stage1b_cpu_smoke_v2",
        "prelock_v2_sha256": EXPECTED_PRELOCK_S1B_V2_SHA256,
        "uid": os.getuid(),
        "cuda_available": bool(torch.cuda.is_available()),
        "network_blocked_verified": True,
        "zero_real_data_touched": True,
        "positive_tests": results,
        "negative_tests": neg_tests,
        "n_positive_tests_passed": len(results),
        "n_negative_tests_passed": len(neg_tests),
        "all_smoke_tests_pass": True,
    }
    payload = strict_json_dumps(report).encode("utf-8")
    write_exclusive_file_bytes(smoke_out, payload)
    os.chmod(str(smoke_out), 0o444)
    return report


# ---------------------------------------------------------------------------
# 8. Real Stage-1B Read-Only Entrypoint (STRICTLY GATED — Requires Codex #1 Sign-Off!)
# ---------------------------------------------------------------------------

def run_real_9n9c_stage1b_readonly_audit(out_dir: Path) -> Dict[str, Any]:
    """Single read-only CPU audit of frozen Stage-1 `9N9C set u` blind lock (`eba29164`).
    Pre-claim checks (`-O`, UID 65534, existing `out_dir`) run BEFORE any write!
    """
    _reject_optimized_mode()
    _require_nobody_uid()
    _verify_network_blocked()
    _require(not out_dir.exists(), f"Refusing to overwrite existing output dir: {out_dir}")
    _require(not torch.cuda.is_available(), "Stage-1B must run pure CPU (CUDA_VISIBLE_DEVICES='')")

    stage1_dir = C3D / "stage1_9N9C_u_boltz2_blind_locked_v1"
    expected_s1_shas = {
        "PUBLISH_MANIFEST.json": EXPECTED_REAL_ANCHORS["stage1_manifest_sha256"],
        "stage1_9N9C_u_boltz2_blind_lock.json": EXPECTED_REAL_ANCHORS["stage1_lock_sha256"],
        "stage1_9N9C_u_boltz2_raw_coords.pt": EXPECTED_REAL_ANCHORS["stage1_raw_coords_sha256"],
        "r2_repeat_excluded_coords.pt": EXPECTED_REAL_ANCHORS["stage1_r2_coords_sha256"],
    }

    with ExclusiveRunPublisher(out_dir) as publisher:
        # Take exact 4-file Stage-1 read-only snapshot BEFORE first reading ANY Stage-1 file! (§138)
        before_snap = snapshot_readonly_bundle(stage1_dir, expected_s1_shas)

        # Verify all blind anchors inside publisher so any failure archives 0444 RUN_FAILED.json!
        m_d0_path = ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json"
        m_p5_path = P5D / "blind_workspace/phase5_blind_manifest.json"
        pkts_path = C2B / "blind_packets" / "9N9C_blind_packets.json"
        for ak, ap in (
            ("prelock_s1b_v2_sha256", PRELOCK_S1B_V2_PATH),
            ("blind_inputs_manifest_v2_sha256", m_d0_path),
            ("phase5_blind_manifest_sha256", m_p5_path),
            ("blind_packets_sha256", pkts_path),
            ("ops_sha256", C2B / "sparse_dist_ops.py"),
            ("local_em_ops_sha256", C2A / "local_em_ops.py"),
        ):
            _require(ap.exists() and sha256_file(ap) == EXPECTED_REAL_ANCHORS[ak], f"Anchor SHA mismatch: {ak} ({ap})")

        m_d0 = json.loads(m_d0_path.read_text(encoding="utf-8"))["targets"]
        m_p5 = json.loads(m_p5_path.read_text(encoding="utf-8"))["targets"]
        rec = {**m_d0, **m_p5}["9N9C"]
        ent0, ent1 = rec["sequences"][0], rec["sequences"][1]
        prot_seq, rna_seq = str(ent0["sequence"]), str(ent1["sequence"])
        _require(len(prot_seq) == EXPECTED_REAL_ANCHORS["prot_len_9n9c"] and len(rna_seq) == EXPECTED_REAL_ANCHORS["rna_len_9n9c"], "9N9C seq lengths mismatch")
        _require(sha256_bytes(prot_seq.encode("ascii")) == EXPECTED_REAL_ANCHORS["prot_seq_sha256"], "9N9C prot SHA mismatch")
        _require(sha256_bytes(rna_seq.encode("ascii")) == EXPECTED_REAL_ANCHORS["rna_seq_sha256"], "9N9C RNA SHA mismatch")

        approved_blind_root = (ROOT / "RFM_rnp_exec").resolve()
        p_msa_raw = Path(ent0["unpairedMsaPath"])
        prot_a3m_path = ((p_msa_raw / "non_pairing.a3m") if p_msa_raw.is_dir() else p_msa_raw).resolve()
        _require(approved_blind_root in prot_a3m_path.parents and "sealed" not in prot_a3m_path.as_posix().lower(), f"A3M outside blind root: {prot_a3m_path}")

        s1_lock = json.loads((stage1_dir / "stage1_9N9C_u_boltz2_blind_lock.json").read_text(encoding="utf-8"))
        base_pkg = build_boltz2_offline_ref_free_topology(
            name="9N9C_stage1_u",
            prot_seq=prot_seq,
            rna_seq=rna_seq,
            prot_a3m_path=prot_a3m_path,
            mol_dir=BOLTZ_MOLS_DIR,
            expected_a3m_sha256=EXPECTED_REAL_ANCHORS["msa_9n9c_a3m_sha256"],
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            a3m_parse_max_seqs=A3M_PARSE_MAX_SEQS,
            featurizer_max_seqs=FEATURIZER_MAX_SEQS,
            expected_stage1_atom_names_sha256=EXPECTED_REAL_ANCHORS["atom_names_sha256"],
            expected_stage1_shared_shas=s1_lock["shared_feats_base_shas"],
            expected_stage1_shared_digest=EXPECTED_REAL_ANCHORS["shared_feats_base_digest"],
        )
        blind_pkts = json.loads(pkts_path.read_text(encoding="utf-8"))["packets"]
        packets_by_id = {pid: blind_pkts[pid] for pid in SELECTED_9N9C_PIDS}

        provenance = {
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "prelock_s1b_v2_sha256": EXPECTED_PRELOCK_S1B_V2_SHA256,
            "stage1_bundle_shas": expected_s1_shas,
            "blind_inputs_manifest_v2_sha256": EXPECTED_REAL_ANCHORS["blind_inputs_manifest_v2_sha256"],
            "phase5_blind_manifest_sha256": EXPECTED_REAL_ANCHORS["phase5_blind_manifest_sha256"],
            "blind_packets_sha256": EXPECTED_REAL_ANCHORS["blind_packets_sha256"],
            "msa_9n9c_a3m_sha256": EXPECTED_REAL_ANCHORS["msa_9n9c_a3m_sha256"],
            "ops_sha256": EXPECTED_REAL_ANCHORS["ops_sha256"],
            "local_em_ops_sha256": EXPECTED_REAL_ANCHORS["local_em_ops_sha256"],
            "prot_seq_sha256": EXPECTED_REAL_ANCHORS["prot_seq_sha256"],
            "rna_seq_sha256": EXPECTED_REAL_ANCHORS["rna_seq_sha256"],
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "uid": os.getuid(),
        }
        return execute_stage1b_audit_core(
            stage1_bundle_dir=stage1_dir,
            expected_stage1_file_shas=expected_s1_shas,
            base_topo_pkg=base_pkg,
            packets_by_id=packets_by_id,
            provenance=provenance,
            out_dir=out_dir,
            run_mode="REAL_9N9C_STAGE1B_READONLY",
            publisher=publisher,
            before_snap=before_snap,
            expected_pids=SELECTED_9N9C_PIDS,
            expected_S=EXPECTED_MULTIPLICITY,
            expected_a_pad=EXPECTED_REAL_ANCHORS["a_pad_9n9c"],
            expected_n_unique_groups=16,
            expected_duplicate_pairs=EXPECTED_DUPLICATE_ARM_PAIRS,
        )


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #3 Stage-1B Read-Only Blind Intrinsic Geometry Audit")
    ap.add_argument("--smoke_test", action="store_true", help="Run offline pure-CPU synthetic verification suite (T0-T8 + negative/rollback)")
    ap.add_argument("--smoke_out", type=str, default="", help="Exclusive output JSON path for --smoke_test")
    ap.add_argument("--run_9n9c_stage1b", action="store_true", help="Run authorized read-only CPU audit on frozen Stage-1 9N9C blind lock")
    ap.add_argument("--out_dir", type=str, default="", help="Exclusive output directory for --run_9n9c_stage1b")
    args = ap.parse_args()

    if args.smoke_test:
        _require(bool(args.smoke_out), "--smoke_out required with --smoke_test")
        rep = run_offline_cpu_smoke_test(Path(args.smoke_out))
        print(f"STAGE1B_SMOKE_PASS=TRUE pos={rep['n_positive_tests_passed']} neg={rep['n_negative_tests_passed']}")
    elif args.run_9n9c_stage1b:
        _require(bool(args.out_dir), "--out_dir required with --run_9n9c_stage1b")
        res = run_real_9n9c_stage1b_readonly_audit(Path(args.out_dir))
        print(f"STAGE1B_REAL_PASS=TRUE manifest_sha={res['publish_info']['manifest_sha256']}")
    else:
        raise SystemExit("Must pass exactly one of --smoke_test or --run_9n9c_stage1b")


if __name__ == "__main__":
    main()
